import argparse
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import networkx as nx
import osmnx as ox
import pandas as pd
from osmnx import _osm_xml
from osmnx import _overpass
import datetime
import json
import platform
import threading
import traceback
import psutil
from osmnx import _overpass as _ox_overpass
from typing import Tuple
import math
try:
    from neo4j import GraphDatabase
except ImportError:
    GraphDatabase = None


ox.settings.use_cache = False
ox.settings.log_console = True

HIGHWAY_REGEX = "motorway|trunk|primary|secondary|tertiary|residential|unclassified|service"
CUSTOM_FILTER = f'["highway"~"{HIGHWAY_REGEX}"]'


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')


def set_overpass_server(url):
    """Local Overpass server: change only the URL (and no rate limit, it is our own server).
    url None = public Overpass API with all OSMnx defaults."""
    if url:
        url = url.rstrip('/')
        if url.endswith('/interpreter'):
            url = url[:-len('/interpreter')]
        ox.settings.overpass_url = url
        ox.settings.overpass_rate_limit = False


def osmnx_settings():
    names = ['overpass_url', 'overpass_rate_limit', 'requests_timeout', 'overpass_memory', 'max_query_area_size',
             'overpass_settings', 'use_cache', 'log_console', 'requests_kwargs', 'http_user_agent']
    return {n: repr(getattr(ox.settings, n, 'n/a')) for n in names}


REQUESTS = {'count': 0, 'seconds': 0.0, 'planned': None, 'current': 0, 'remarks': []}
_osmnx_overpass_request = _ox_overpass._overpass_request


class OverpassRemarkError(RuntimeError):
    """Overpass answered with a runtime error remark: the answer is incomplete."""


def _overpass_request_logged(data, **kwargs):
    if REQUESTS.get('depth', 0) > 0:
        # OSMnx repeats a request itself after HTTP 429 or 504 (calls _overpass_request again): same sub-query
        REQUESTS['osmnx_repeats'] = REQUESTS.get('osmnx_repeats', 0) + 1
        print(f"[{utc_now()}] Overpass: OSMnx repeats the request (after HTTP 429/504)", flush=True)
        return _osmnx_overpass_request(data, **kwargs)
    REQUESTS['current'] += 1
    k = REQUESTS['current']
    n = REQUESTS['planned']
    label = f"sub-query {k} of {n}" if n else f"request {k}"
    print(f"[{utc_now()}] Overpass {label}: start", flush=True)
    t = time.time()
    REQUESTS['depth'] = 1
    try:
        response = _osmnx_overpass_request(data, **kwargs)
    except Exception:
        REQUESTS['seconds'] += time.time() - t
        REQUESTS['failed_request'] = label
        print(f"[{utc_now()}] Overpass {label}: failed after {time.time() - t:.2f} s", flush=True)
        raise
    finally:
        REQUESTS['depth'] = 0
    REQUESTS['seconds'] += time.time() - t
    print(f"[{utc_now()}] Overpass {label}: answer in {time.time() - t:.2f} s", flush=True)
    remark = response.get('remark') if isinstance(response, dict) else None
    if remark:
        REQUESTS['remarks'].append(f"{label}: {remark}")
        print(f"Overpass remark ({label}): {remark}", flush=True)
        if 'runtime error' in str(remark).lower():
            REQUESTS['failed_request'] = label
            raise OverpassRemarkError(f"Overpass remark on {label}: {remark}")
    REQUESTS['count'] += 1
    elements = response.get("elements", [])
    node_ids = {e["id"] for e in elements if e.get("type") == "node"}
    bad_ways = {e["id"] for e in elements
                if e.get("type") == "way" and any(nd not in node_ids for nd in e.get("nodes", []))}
    if bad_ways:
        print(f"Dropped {len(bad_ways)} way(s) that reference nodes missing from the "
              f"Overpass response: {sorted(bad_ways)}")
        response = dict(response)
        response["elements"] = [e for e in elements
                                if not (e.get("type") == "way" and e["id"] in bad_ways)]
    return response


_ox_overpass._overpass_request = _overpass_request_logged

if hasattr(_ox_overpass, '_make_overpass_polygon_coord_strs'):
    _original_coord_strs = _ox_overpass._make_overpass_polygon_coord_strs

    def _coord_strs_counted(polygon):
        result = _original_coord_strs(polygon)
        REQUESTS['planned'] = len(result)
        REQUESTS['current'] = 0
        print(f"[{utc_now()}] OSMnx divided the query area into {len(result)} sub-queries", flush=True)
        return result

    _ox_overpass._make_overpass_polygon_coord_strs = _coord_strs_counted


def error_info(exc, phase=None, extra=None):
    """Error message, HTTP code (if any) and traceback of an exception"""
    msg = str(exc)
    code = None
    resp = getattr(exc, 'response', None)
    if resp is not None and getattr(resp, 'status_code', None) is not None:
        code = int(resp.status_code)
    else:
        m = re.search(r'responded:?\s*(\d{3})', msg) or re.search(r'\b(4\d\d|5\d\d)\s+(Client|Server)?\s*Error', msg)
        if m:
            code = int(m.group(1))
    info = {'time_utc': utc_now(), 'phase': phase, 'type': type(exc).__module__ + '.' + type(exc).__name__,
            'message': msg[:5000], 'http_code': code,
            'traceback': ''.join(traceback.format_exception(type(exc), exc, exc.__traceback__))[-20000:]}
    if extra:
        info.update(extra)
    return info


class ProcessMemoryMonitor:
    """Peak RSS of this process and its children: largest single process and all processes together"""

    def __init__(self, interval=0.5, extra_names=()):
        self.proc = psutil.Process(os.getpid())
        self.extra_names = set(extra_names)
        self.peak_all = 0
        self.peak_largest = 0
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, args=(interval,), daemon=True)
        self._t.start()

    def _run(self, interval):
        while not self._stop.is_set():
            try:
                sizes = [self.proc.memory_info().rss]
                children = self.proc.children(recursive=True)
                pids = {c.pid for c in children}
                for c in children:
                    try:
                        sizes.append(c.memory_info().rss)
                    except psutil.Error:
                        pass
                if self.extra_names:
                    for q in psutil.process_iter(['name']):
                        if q.info.get('name') in self.extra_names and q.pid not in pids:
                            try:
                                sizes.append(q.memory_info().rss)
                            except psutil.Error:
                                pass
                self.peak_all = max(self.peak_all, sum(sizes))
                self.peak_largest = max(self.peak_largest, max(sizes))
            except psutil.Error:
                pass
            self._stop.wait(interval)

    def stop(self):
        self._stop.set()
        self._t.join(timeout=5)
        return {'python_peak_largest_process_gb': round(self.peak_largest / 1024 ** 3, 3),
                'python_peak_all_processes_gb': round(self.peak_all / 1024 ** 3, 3)}


def _docker(args):
    return subprocess.run(['docker'] + args, capture_output=True, text=True, timeout=60)


class ContainerMemoryMonitor:
    """Peak memory of a Docker container (as shown by docker stats: usage minus inactive file cache), sampled
    every second from the cgroup files, or with docker stats if the cgroup files cannot be read."""

    def __init__(self, container, interval=1.0):
        self.container = container
        self.peak = 0
        self.samples = 0
        self.method = None
        self.cgroup = self._find_cgroup()
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, args=(interval,), daemon=True)
        self._t.start()

    def _find_cgroup(self):
        try:
            cid = _docker(['inspect', '-f', '{{.Id}}', self.container]).stdout.strip()
        except Exception:
            return None
        if not cid:
            return None
        for d in [f'/sys/fs/cgroup/system.slice/docker-{cid}.scope', f'/sys/fs/cgroup/docker/{cid}',
                  f'/sys/fs/cgroup/memory/docker/{cid}', f'/sys/fs/cgroup/memory/system.slice/docker-{cid}.scope']:
            if os.path.isdir(d):
                return d
        return None

    @staticmethod
    def _stat(path, key):
        with open(path) as f:
            for line in f:
                k, v = line.split()[:2]
                if k == key:
                    return int(v)
        return 0

    def _read_cgroup(self):
        d = self.cgroup
        if os.path.exists(os.path.join(d, 'memory.current')):
            usage = int(open(os.path.join(d, 'memory.current')).read())
            return usage - self._stat(os.path.join(d, 'memory.stat'), 'inactive_file'), 'cgroup v2'
        usage = int(open(os.path.join(d, 'memory.usage_in_bytes')).read())
        return usage - self._stat(os.path.join(d, 'memory.stat'), 'total_inactive_file'), 'cgroup v1'

    def _read_docker_stats(self):
        out = _docker(['stats', '--no-stream', '--format', '{{.MemUsage}}', self.container]).stdout.strip()
        m = re.match(r'([\d.]+)\s*([KMGT]?i?B)', out)
        if not m:
            return None, 'docker stats'
        mult = {'B': 1, 'KiB': 1024, 'MiB': 1024 ** 2, 'GiB': 1024 ** 3, 'TiB': 1024 ** 4,
                'kB': 1000, 'KB': 1000, 'MB': 1000 ** 2, 'GB': 1000 ** 3, 'TB': 1000 ** 4}
        return int(float(m.group(1)) * mult.get(m.group(2), 1)), 'docker stats'

    def _run(self, interval):
        while not self._stop.is_set():
            value = None
            try:
                if self.cgroup:
                    value, self.method = self._read_cgroup()
            except Exception:
                self.cgroup = None
            if value is None:
                try:
                    value, self.method = self._read_docker_stats()
                except Exception:
                    value = None
            if value is not None:
                self.peak = max(self.peak, value)
                self.samples += 1
            self._stop.wait(interval)

    def stop(self):
        self._stop.set()
        self._t.join(timeout=10)
        return {'neo4j_container': self.container, 'neo4j_container_peak_gb': round(self.peak / 1024 ** 3, 3),
                'neo4j_memory_method': self.method, 'neo4j_memory_samples': self.samples}


def neo4j_environment(driver, container):
    """Neo4j version, edition, APOC version, memory settings (from the server and from the container)"""
    info = {}
    try:
        with driver.session() as s:
            rows = s.run("CALL dbms.components() YIELD name, versions, edition "
                         "RETURN name, versions, edition").values()
            info['neo4j_components'] = [[r[0], r[1], r[2]] for r in rows]
            try:
                info['apoc_version'] = s.run("RETURN apoc.version()").single()[0]
            except Exception as e:
                info['apoc_version'] = f'n/a ({e})'
            try:
                rows = s.run("SHOW SETTINGS YIELD name, value WHERE name STARTS WITH 'server.memory' "
                             "OR name STARTS WITH 'db.memory' OR name = 'server.directories.import' "
                             "RETURN name, value").values()
                info['neo4j_settings'] = {r[0]: r[1] for r in rows}
            except Exception as e:
                info['neo4j_settings'] = f'n/a ({e})'
    except Exception as e:
        info['neo4j_error'] = str(e)
    if container:
        try:
            info['docker_image'] = _docker(['inspect', '-f', '{{.Config.Image}}', container]).stdout.strip()
            env = _docker(['inspect', '-f', '{{range .Config.Env}}{{println .}}{{end}}', container]).stdout
            info['docker_memory_env'] = [e for e in env.splitlines()
                                         if 'memory' in e.lower() or 'heap' in e.lower() or 'pagecache' in e.lower()]
        except Exception as e:
            info['docker_error'] = str(e)
    return info


class RunSummary:
    """run_summary.json: environment, settings, phases (UTC start/end, seconds), memory, graph, outcome, errors"""

    def __init__(self, path, **fields):
        self.path = path
        self.t0 = time.time()
        self.data = {
            'start_utc': utc_now(),
            'host': platform.node(),
            'python': sys.version.split()[0],
            'osmnx': ox.__version__,
            'networkx': __import__('networkx').__version__,
            'pandas': __import__('pandas').__version__,
            'cpu_logical': os.cpu_count(),
            'ram_total_gb': round(psutil.virtual_memory().total / 1024 ** 3, 1),
            'load_average_before': list(os.getloadavg()),
            'osmnx_settings': osmnx_settings(),
            'phases': [],
            'errors': [],
            'outcome': None,
        }
        self.data.update(fields)
        self._open = {}
        self.write()

    def phase_start(self, name):
        self._open[name] = (time.time(), utc_now())
        print(f"[{utc_now()}] Phase start: {name}", flush=True)

    def phase_end(self, name, **extra):
        t, start = self._open.pop(name)
        rec = {'phase': name, 'start_utc': start, 'end_utc': utc_now(), 'seconds': round(time.time() - t, 3)}
        rec.update(extra)
        self.data['phases'].append(rec)
        print(f"[{utc_now()}] Phase end: {name} ({rec['seconds']:.2f} s)", flush=True)
        self.write()

    def current_phase(self):
        return next(iter(self._open), None)

    def add_error(self, info):
        self.data['errors'].append(info)
        self.write()

    def elapsed(self):
        return round(time.time() - self.t0, 3)

    def write(self):
        tmp = self.path + '.tmp'
        with open(tmp, 'w') as f:
            json.dump(self.data, f, indent=2, default=str)
        os.replace(tmp, self.path)


NUMERIC_DOUBLE_FIELDS = {'lat', 'lon', 'x', 'y', 'distance', 'length', 'street_count'}


def build_header(columns, id_col=None, id_space=None, start_id_col=None, end_id_col=None,
                 start_id_space=None, end_id_space=None):
    headers = []
    for col in columns:
        if id_col and col == id_col:
            headers.append(f'{col}:ID({id_space})' if id_space else 'id:ID')
        elif start_id_col and col == start_id_col:
            headers.append(f':START_ID({start_id_space})' if start_id_space else ':START_ID')
        elif end_id_col and col == end_id_col:
            headers.append(f':END_ID({end_id_space})' if end_id_space else ':END_ID')
        elif col == 'edge_type':
            headers.append(':TYPE')
        elif col in NUMERIC_DOUBLE_FIELDS:
            headers.append(f"{col}:DOUBLE")
        else:
            headers.append(f"{col}:STRING")
    return headers


def _clean_column(s):
    if not (pd.api.types.is_object_dtype(s.dtype) or pd.api.types.is_string_dtype(s.dtype)):
        return s
    is_text = s.map(lambda v: isinstance(v, str))
    if not is_text.any():
        return s
    s = s.copy()
    s[is_text] = (s[is_text].str.replace('\n', ' ', regex=False).str.replace('\r', ' ', regex=False)
                  .str.replace('"', "'", regex=False))
    return s


def _write(df, path, **header_kwargs):
    header = build_header(list(df.columns), **header_kwargs)
    out = pd.DataFrame({c: _clean_column(df[c]) for c in df.columns})
    with open(path, 'w', newline='') as f:
        f.write(','.join(header) + '\n')
    out.to_csv(path, mode='a', index=False, header=False)
    return len(out)


def write_nodes(nodes_df, path):
    """nodes_df must contain the column osmnode_id"""
    cols = ['osmnode_id'] + [c for c in nodes_df.columns if c != 'osmnode_id']
    return _write(nodes_df[cols], path, id_col='osmnode_id', id_space='RoadJunction')


def write_rels(rels_df, path):
    """rels_df must contain the columns source_id and target_id; the relationship type is ROUTE"""
    cols = ['source_id', 'target_id'] + [c for c in rels_df.columns if c not in ('source_id', 'target_id', 'edge_type')]
    df = rels_df[cols].copy()
    df['edge_type'] = 'ROUTE'
    return _write(df, path, start_id_col='source_id', end_id_col='target_id',
                  start_id_space='RoadJunction', end_id_space='RoadJunction')


class App:
    def __init__(self, uri, user, password):
        self.driver = GraphDatabase.driver(uri, auth=(user, password))

    def close(self):
        self.driver.close()

    def creation_graph(self, file):
        with self.driver.session() as session:
            result = session.execute_write(self._creation_graph, file)
            return result

    @staticmethod
    def _creation_graph(tx, file):
        result = tx.run("""
                        CALL apoc.import.graphml($file, {storeNodeIds: true, defaultRelationshipType: 'ROUTE', batchSize:2000});
                    """, file=file)
        return result.values()

    def get_path(self):
        with self.driver.session() as session:
            result = session.execute_write(self._get_path)
            return result

    @staticmethod
    def _get_path(tx):
        result = tx.run("""
                            Call dbms.listConfig() yield name,value where name = 'dbms.directories.neo4j_home' return value;
                        """)
        return result.values()

    def get_import_folder_name(self):
        with self.driver.session() as session:
            result = session.execute_write(self._get_import_folder_name)
            return result

    @staticmethod
    def _get_import_folder_name(tx):
        result = tx.run("""
                        Call dbms.listConfig() yield name,value where name = 'dbms.directories.import' return value;
                    """)
        return result.values()

    def set_label(self):
        with self.driver.session() as session:
            result = session.execute_write(self._creation_label)
            return result

    @staticmethod
    def _creation_label(tx):
        result = tx.run("""
                        MATCH (n) SET n:RoadJunction;
                    """)
        return result.values()

    def set_location(self):
        with self.driver.session() as session:
            result = session.execute_write(self._creation_location)
            return result

    @staticmethod
    def _creation_location(tx):
        result = tx.run("""
            MATCH (n:RoadJunction)
            WHERE n.y IS NOT NULL AND n.x IS NOT NULL
            SET n.location = point({latitude: toFloat(n.y), longitude: toFloat(n.x)}),
                n.lat = toFloat(n.y),
                n.lon = toFloat(n.x),
                n.geometry = CASE
                    WHEN n.y IS NOT NULL AND n.x IS NOT NULL
                    THEN 'POINT(' + toString(toFloat(n.y)) + ' ' + toString(toFloat(n.x)) + ')'
                    ELSE null
                END
        """)
        return result.values()

    def set_geometry(self):
        with self.driver.session() as session:
            result = session.execute_write(self._set_geometry)
            return result

    @staticmethod
    def _set_geometry(tx):
        result = tx.run("""
            MATCH (n:RoadJunction)
            WHERE n.lon IS NOT NULL AND n.lat IS NOT NULL AND n.geometry IS NULL
            SET n.geometry = 'POINT(' + toString(n.lat) + ' ' + toString(n.lon) + ')'
        """)
        return result.values()

    def set_distance(self):
        with self.driver.session() as session:
            result = session.execute_write(self._set_distance)
            return result

    @staticmethod
    def _set_distance(tx):
        result = tx.run("""
                           MATCH (n:RoadJunction)-[r:ROUTE]-() 
                           SET r.distance=tofloat(r.length), r.status='active'
                       """)
        return result.values()

    def export_to_csv(self, nodes_filename, rels_filename, center_lat, center_lon, total_distance_km):
        """Export nodes and relationships to separate CSVs with individual property headers, filtered by square boundary"""
        with self.driver.session() as session:
            result = session.execute_write(self._export_to_csv, nodes_filename, rels_filename, center_lat,
                                               center_lon,
                                               total_distance_km)
            return result

    @staticmethod
    def _export_to_csv(tx, nodes_filename, rels_filename, center_lat, center_lon, total_distance_km):
        min_lon, min_lat, max_lon, max_lat = ox.utils_geo.bbox_from_point(
            (center_lat, center_lon), dist=total_distance_km * 1000)

        nodes_result = tx.run("""
            MATCH (n:RoadJunction)
            WHERE n.lat >= $min_lat AND n.lat <= $max_lat
            AND n.lon >= $min_lon AND n.lon <= $max_lon
            RETURN n.id AS id, 
                   n.lat AS lat, 
                   n.lon AS lon, 
                   n.highway AS highway, 
                   n.osmid AS osmid,
                   n.geometry AS geometry,
                   n.street_count AS street_count,
                   n.unit AS unit
        """, min_lat=min_lat, max_lat=max_lat, min_lon=min_lon, max_lon=max_lon)

        nodes_records = []
        for record in nodes_result:
            nodes_records.append({
                'id': record['id'],
                'lat': record['lat'],
                'lon': record['lon'],
                'highway': record['highway'],
                'osmid': record['osmid'],
                'geometry': record['geometry'],
                'street_count': record['street_count'],
                'unit': record['unit']
            })

        rels_result = tx.run("""
            MATCH (n:RoadJunction)-[r:ROUTE]->(m:RoadJunction)
            WHERE n.lat >= $min_lat AND n.lat <= $max_lat
            AND n.lon >= $min_lon AND n.lon <= $max_lon
            AND m.lat >= $min_lat AND m.lat <= $max_lat
            AND m.lon >= $min_lon AND m.lon <= $max_lon
            RETURN n.id AS source_id, 
                   m.id AS target_id, 
                   r.distance AS distance, 
                   r.length AS length, 
                   r.status AS status, 
                   r.highway AS highway, 
                   r.access AS access, 
                   r.driveable AS driveable, 
                   r.name AS name, 
                   r.maxspeed AS maxspeed,
                   r.oneway AS oneway,
                   r.osmid AS osmid,
                   r.reversed AS reversed,
                   r.lanes AS lanes,
                   r.ref AS ref,
                   r.junction AS junction
        """, min_lat=min_lat, max_lat=max_lat, min_lon=min_lon, max_lon=max_lon)

        rels_records = []
        for record in rels_result:
            rels_records.append({
                'source_id': record['source_id'],
                'target_id': record['target_id'],
                'distance': record['distance'],
                'length': record['length'],
                'status': record['status'],
                'highway': record['highway'],
                'access': record['access'],
                'driveable': record['driveable'],
                'name': record['name'],
                'maxspeed': record['maxspeed'],
                'oneway': record['oneway'],
                'osmid': record['osmid'],
                'reversed': record['reversed'],
                'lanes': record['lanes'],
                'ref': record['ref'],
                'junction': record['junction']
            })

        return nodes_records, rels_records

    @staticmethod
    def km_to_degrees(km_lat: float, km_lon: float, reference_lat: float) -> Tuple[float, float]:
        """Convert kilometers to degrees (same Earth radius as OSMnx, 6,371,009 m)"""
        earth_radius_km = 6371.009
        degrees_lat = math.degrees(km_lat / earth_radius_km)
        degrees_lon = math.degrees(km_lon / earth_radius_km) / math.cos(math.radians(reference_lat))
        return degrees_lat, degrees_lon

    def clear_database(self):
        """Clear all nodes and relationships from Neo4j"""
        with self.driver.session() as session:
            result = session.execute_write(self._clear_database)
            return result

    @staticmethod
    def _clear_database(tx):
        tx.run("MATCH (n:RoadJunction) DETACH DELETE n")
        return True

    def drop_index_if_exists(self):
        """Drop the index on :RoadJunction(id) if it exists"""
        with self.driver.session() as session:
            session.execute_write(self._drop_index_if_exists)

    @staticmethod
    def _drop_index_if_exists(tx):
        tx.run("""
            CALL db.indexes() YIELD name, labelsOrTypes, properties
            WHERE labelsOrTypes = ['RoadJunction'] AND properties = ['id']
            WITH 'DROP INDEX ' + name AS dropStatement
            CALL apoc.cypher.run(dropStatement, {}) YIELD value
            RETURN value
        """)

    def set_index(self):
        with self.driver.session() as session:
            result = session.execute_write(self._set_index)
            return result

    @staticmethod
    def _set_index(tx):
        result = tx.run("""
                       CREATE INDEX ON :RoadJunction(id)
                   """)
        return result.values()

    def generate_spatial_layer(self):
        with self.driver.session() as session:
            result = session.execute_write(self._generate_spatial_layer)
            return result

    @staticmethod
    def _generate_spatial_layer(tx):
        result = tx.run("""
                    CALL spatial.layers()
                    """)
        if len(result.values()) == 0:
            result = tx.run("""
                    CALL spatial.addWKTLayer('spatial', 'geometry')
                    """)
        return result.values()

    def import_nodes_in_spatial_layer(self):
        with self.driver.session() as session:
            result = session.execute_write(self._import_nodes_in_spatial_layer)
            return result

    @staticmethod
    def _import_nodes_in_spatial_layer(tx):
        tx.run("""
            MATCH (n:RoadJunction)
            WHERE n.geometry IS NULL AND n.lat IS NOT NULL AND n.lon IS NOT NULL
            SET n.geometry = 'POINT(' + toString(n.lat) + ' ' + toString(n.lon) + ')'
        """)
        result = tx.run("""
            MATCH (n:RoadJunction)
            WHERE n.geometry IS NOT NULL
            CALL spatial.addNode('spatial', n) YIELD node
            RETURN node
        """)
        return result.values()

    def import_csv_to_neo4j(self, csv_filename):
        """Import CSV data back to Neo4j in batches using apoc.periodic.iterate"""
        with self.driver.session() as session:
            result = session.execute_write(self._import_csv_to_neo4j, csv_filename)
            return result

    @staticmethod
    def _import_csv_to_neo4j(tx, csv_filename):
        result = tx.run("""
            CALL apoc.periodic.iterate(
                'LOAD CSV WITH HEADERS FROM $file AS row RETURN row',
                'MERGE (source:RoadJunction {id: row.source_id})
                 SET source.lat = toFloat(row.source_lat),
                     source.lon = toFloat(row.source_lon),
                     source.highway = row.source_highway,
                     source.osmid = row.source_osmid,
                     source.geometry = row.source_geometry,
                     source.street_count = toInteger(row.source_street_count),
                     source.unit = toFloat(row.source_unit)
                 MERGE (target:RoadJunction {id: row.target_id})
                 SET target.lat = toFloat(row.target_lat),
                     target.lon = toFloat(row.target_lon),
                     target.highway = row.target_highway,
                     target.osmid = row.target_osmid,
                     target.geometry = row.target_geometry,
                     target.street_count = toInteger(row.target_street_count),
                     target.unit = toFloat(row.target_unit)
                 MERGE (source)-[r:ROUTE]->(target)
                 SET r.distance = toFloat(row.route_distance),
                     r.length = toFloat(row.route_length),
                     r.status = row.route_status,
                     r.highway = row.route_highway,
                     r.access = row.route_access,
                     r.driveable = row.route_driveable,
                     r.name = row.route_name,
                     r.maxspeed = row.route_maxspeed,
                     r.oneway = row.route_oneway,
                     r.osmid = row.route_osmid,
                     r.reversed = row.route_reversed',
                {batchSize: 2000, parallel: false, params: {file: $file}}
            )
            YIELD batches, total RETURN batches, total
        """, file=f'file:///{csv_filename}')
        return result.values()

    def mark_driveable_roadjunctions(self):
        with self.driver.session() as session:
            session.execute_write(self._mark_driveable_roadjunctions)

    @staticmethod
    def _mark_driveable_roadjunctions(tx):
        tx.run("""
               MATCH ()-[r:ROUTE]-()
               WHERE r.driveable = 'True' OR r.driveable = 'true' OR r.driveable = true
               SET r.driveable = true
           """).consume()

        tx.run("""
               MATCH (n:RoadJunction)
               SET n.driveable = false
           """).consume()

        tx.run("""
               MATCH (n:RoadJunction)-[r:ROUTE]-()
               WHERE r.driveable = true
               SET n.driveable = true
           """).consume()

def graph_size(driver):
    """Number of RoadJunction nodes and ROUTE relationships in the database"""
    with driver.session() as s:
        n = s.run("MATCH (n:RoadJunction) RETURN count(n)").single()[0]
        m = s.run("MATCH (:RoadJunction)-[r:ROUTE]->(:RoadJunction) RETURN count(r)").single()[0]
    return n, m


DOCKER = {'container': None, 'host': None, 'inside': None}


def local_network_reader(xml_path):
    """As in road_network_local_file.py: the ways of the local XML file that match the highway filter and their
    nodes, in the same format as the Overpass answer."""
    pattern = re.compile(HIGHWAY_REGEX)

    def download(polygon, network_type, custom_filter):
        data = _osm_xml._overpass_json_from_xml(xml_path, "utf-8")
        ways = [e for e in data["elements"]
                if e.get("type") == "way" and pattern.search(str(e.get("tags", {}).get("highway", "")))]
        used = {n for w in ways for n in w.get("nodes", [])}
        nodes = [e for e in data["elements"] if e.get("type") == "node" and e["id"] in used]
        print(f"Local file: {len(ways)} ways and {len(nodes)} nodes after the highway filter")
        return [{"elements": nodes + ways}]

    return download


def to_container(path):
    path = os.path.abspath(path)
    host = DOCKER['host'].rstrip('/')
    if not (path == host or path.startswith(host + '/')):
        raise SystemExit(f"{path} is not inside the mounted folder {host}")
    return DOCKER['inside'].rstrip('/') + path[len(host):]


def osmium(args, paths):
    if DOCKER['container']:
        args = [to_container(a) if i in paths else a for i, a in enumerate(args)]
        cmd = ['docker', 'exec', DOCKER['container'], 'osmium'] + args
    else:
        cmd = ['osmium'] + args
    print("$ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def flatten(value):
    if isinstance(value, list):
        return ";".join(str(v) for v in value)
    return value


def graph_tables(G):
    """Nodes and relationships with all OSM properties (as extract_nodes_and_relationships of the cell-based
    pipeline)"""
    nodes = []
    for node, data in G.nodes(data=True):
        d = {'osmnode_id': str(node)}
        d['geometry'] = f"POINT({data.get('y')} {data.get('x')})" if data.get('y') and data.get('x') else None
        for k, v in data.items():
            d[k] = flatten(v)
        nodes.append(d)
    rels = []
    for u, v, k, data in G.edges(keys=True, data=True):
        d = {'source_id': str(u), 'target_id': str(v)}
        for key, value in data.items():
            d['osmway_id' if key == 'osmid' else key] = flatten(value)
        if 'status' not in d:
            d['status'] = 'active'
        rels.append(d)
    return pd.DataFrame(nodes), pd.DataFrame(rels)


def set_driveable(G):
    for u, v, k, data in G.edges(keys=True, data=True):
        highway, access = data.get('highway'), data.get('access')
        data['driveable'] = "True"
        if access in {"no", "private"}:
            data['driveable'] = "False"
        elif highway == 'service':
            data['driveable'] = "False"
        elif highway == 'residential' and access == 'private':
            data['driveable'] = "False"


def main():
    p = argparse.ArgumentParser(description='Single OSMnx call, stored in Neo4j (directly or with CSV files).')
    p.add_argument('--area', required=True)
    p.add_argument('--latitude', type=float, required=True)
    p.add_argument('--longitude', type=float, required=True)
    p.add_argument('--distance-km', type=float, required=True, help='D in km')
    p.add_argument('--source', choices=['overpass', 'file'], required=True)
    p.add_argument('--overpass-url', default=None, help='local Overpass server; without it: public Overpass API')
    p.add_argument('--pbf', default=None, help='local .osm.pbf file (--source file)')
    p.add_argument('--docker-container', default=None, help='container with osmium (--source file)')
    p.add_argument('--docker-mount', default=None, help='HOST:INSIDE bind mount of that container')
    p.add_argument('--osm-work-dir', default=None, help='folder for the extracted OSM files (inside HOST when osmium '
                                                         'runs in Docker); default: --output-dir')
    p.add_argument('--storage', choices=['networkx', 'neo4j'], required=True)
    p.add_argument('--output-dir', required=True)
    p.add_argument('--neo4j-url', default=None)
    p.add_argument('--neo4j-user', default=None)
    p.add_argument('--neo4j-import-dir', default=None, help='Neo4j import folder on this machine')
    p.add_argument('--neo4j-container', default=None, help='Docker container of Neo4j (memory)')
    p.add_argument('--output-file', default=None,
                   help='also save the graph as a GraphML file, after the time measurement '
                        '(reference graph of compare_with_single_request.py)')
    a = p.parse_args()

    os.makedirs(a.output_dir, exist_ok=True)
    if a.source == 'overpass':
        set_overpass_server(a.overpass_url)
    endpoint = (a.overpass_url or ox.settings.overpass_url) if a.source == 'overpass' else f'local file {a.pbf}'
    summary = RunSummary(os.path.join(a.output_dir, 'run_summary.json'),
                            area=a.area, strategy='single request', processes=1,
                            data_source=('public Overpass' if a.source == 'overpass' and not a.overpass_url else
                                         'local Overpass' if a.source == 'overpass' else 'local OSM file'),
                            storage=a.storage, overpass_endpoint=endpoint,
                            center=[a.latitude, a.longitude], distance_km=a.distance_km)
    print(f"Run: {summary.data['area']} | single request | {summary.data['data_source']} | {a.storage}")
    print(f"OSMnx settings: {summary.data['osmnx_settings']}", flush=True)

    driver = None
    cmon = None
    if a.storage == 'neo4j':
        if GraphDatabase is None:
            p.error('--storage neo4j needs the neo4j package (pip install neo4j)')
        password = os.environ.get('NEO4J_PASSWORD')
        if not (a.neo4j_url and a.neo4j_user and password and a.neo4j_import_dir):
            p.error('--storage neo4j needs --neo4j-url, --neo4j-user, --neo4j-import-dir and NEO4J_PASSWORD')
        greeter = App(a.neo4j_url, a.neo4j_user, password)
        driver = greeter.driver
        summary.data['neo4j'] = neo4j_environment(driver, a.neo4j_container)
        summary.write()
        if a.neo4j_container:
            cmon = ContainerMemoryMonitor(a.neo4j_container)

    pmon = ProcessMemoryMonitor(extra_names=('osmium',) if a.source == 'file' else ())
    t0 = time.time()
    summary.data['total_start_utc'] = utc_now()
    try:
        if a.source == 'file':
            if a.docker_container:
                DOCKER['container'] = a.docker_container
                DOCKER['host'], DOCKER['inside'] = a.docker_mount.split(':', 1)
            work = a.osm_work_dir or a.output_dir
            os.makedirs(work, exist_ok=True)
            area_pbf = os.path.join(work, 'area.osm.pbf')
            area_xml = os.path.join(work, 'area_highway.osm')
            m_left, m_bottom, m_right, m_top = ox.utils_geo.bbox_from_point(
                (a.latitude, a.longitude), dist=a.distance_km * 1000 + 2000)
            summary.phase_start('osmium extract')
            osmium(['extract', '-b', f'{m_left},{m_bottom},{m_right},{m_top}', '-s', 'complete_ways',
                    a.pbf, '-o', area_pbf, '--overwrite'], paths={5, 7})
            summary.phase_end('osmium extract')
            summary.phase_start('osmium tags-filter')
            osmium(['tags-filter', area_pbf, 'w/highway', '-o', area_xml, '--overwrite'], paths={1, 4})
            summary.phase_end('osmium tags-filter')
            _overpass._download_overpass_network = local_network_reader(Path(area_xml))
            summary.phase_start('OSMnx graph from the local file')
            G = ox.graph_from_point((a.latitude, a.longitude), dist=int(a.distance_km * 1000), dist_type='bbox',
                                    simplify=False, custom_filter=CUSTOM_FILTER)
            summary.phase_end('OSMnx graph from the local file')
        else:
            summary.phase_start('download and graph construction (OSMnx)')
            G = ox.graph_from_point((a.latitude, a.longitude), dist=int(a.distance_km * 1000), dist_type='bbox',
                                    simplify=False, custom_filter=CUSTOM_FILTER)
            summary.phase_end('download and graph construction (OSMnx)',
                              overpass_requests=REQUESTS['count'],
                              overpass_subqueries_planned=REQUESTS['planned'],
                              overpass_seconds=round(REQUESTS['seconds'], 3),
                              osmnx_repeated_requests=REQUESTS.get('osmnx_repeats', 0))
        set_driveable(G)

        if a.storage == 'networkx':
            summary.phase_start('writing the CSV files (neo4j-admin format)')
            nodes_df, rels_df = graph_tables(G)
            n_nodes = write_nodes(nodes_df, os.path.join(a.output_dir, 'fullgraph_nodes.csv'))
            n_rels = write_rels(rels_df, os.path.join(a.output_dir, 'fullgraph_rels.csv'))
            del nodes_df, rels_df
            summary.phase_end('writing the CSV files (neo4j-admin format)')
        else:
            graphml_name = f"single_{a.area.lower().replace(' ', '_')}.graphml"
            summary.phase_start('writing the GraphML file into the Neo4j import folder')
            ox.save_graphml(G, os.path.join(a.neo4j_import_dir, graphml_name))
            summary.phase_end('writing the GraphML file into the Neo4j import folder')
            summary.phase_start('Neo4j: apoc.import.graphml')
            greeter.creation_graph(graphml_name)
            summary.phase_end('Neo4j: apoc.import.graphml')
            summary.phase_start('Neo4j: labels, location, distance, driveable flag')
            greeter.set_label()
            greeter.set_location()
            greeter.set_distance()
            greeter.mark_driveable_roadjunctions()
            summary.phase_end('Neo4j: labels, location, distance, driveable flag')
        total = time.time() - t0
        summary.data['total_end_utc'] = utc_now()
        summary.data['total_seconds'] = round(total, 3)
        summary.data['bulk_import_included'] = False if a.storage == 'networkx' else 'not needed'
        summary.data['outcome'] = 'C'
    except BaseException as e:
        failed_after = time.time() - t0
        info = error_info(e, phase=summary.current_phase(),
                             extra={'failed_after_seconds': round(failed_after, 3),
                                    'overpass_request': REQUESTS.get('failed_request'),
                                    'overpass_subqueries_planned': REQUESTS['planned'],
                                    'overpass_requests_completed': REQUESTS['count'],
                                    'osmnx_repeated_requests': REQUESTS.get('osmnx_repeats', 0)})
        summary.add_error(info)
        summary.data['outcome'] = 'F'
        summary.data['failed_after_seconds'] = round(failed_after, 3)
        summary.data.update(pmon.stop())
        if cmon:
            summary.data.update(cmon.stop())
        summary.data['end_utc'] = utc_now()
        summary.data['overpass_remarks'] = REQUESTS['remarks']
        summary.write()
        print(f"\nRUN FAILED after {failed_after:.2f} s in phase {info['phase']}: {info['type']}: {info['message'][:500]}",
              flush=True)
        if driver:
            driver.close()
        raise

    summary.data.update(pmon.stop())
    if cmon:
        summary.data.update(cmon.stop())
    summary.data['overpass_remarks'] = REQUESTS['remarks']
    if a.storage == 'networkx':
        wcc = nx.number_weakly_connected_components(G)
        scc = [len(c) for c in nx.strongly_connected_components(G)]
        summary.data['graph'] = {'nodes': G.number_of_nodes(), 'edges': G.number_of_edges(),
                                 'csv_node_rows': n_nodes, 'csv_rel_rows': n_rels,
                                 'weakly_connected_components': wcc, 'strongly_connected_components': len(scc),
                                 'largest_scc': max(scc) if scc else 0}
    else:
        n, m = graph_size(driver)
        summary.data['graph'] = {'nodes': G.number_of_nodes(), 'edges': G.number_of_edges(),
                                 'neo4j_roadjunction_nodes': n, 'neo4j_route_relationships': m}
        driver.close()
    summary.data['end_utc'] = utc_now()
    summary.write()
    if a.output_file:
        ox.save_graphml(G, a.output_file)
        print(f"GraphML file: {a.output_file}")
    print(f"\nTotal time: {summary.data['total_seconds']:.2f} s | outcome C | graph {summary.data['graph']}")
    print(f"Memory: {[(k, v) for k, v in summary.data.items() if 'peak' in k]}")
    return 0


if __name__ == '__main__':
    sys.exit(main())

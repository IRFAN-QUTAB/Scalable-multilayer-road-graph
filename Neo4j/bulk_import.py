import argparse
import csv
import json
import os
import re
import subprocess
import datetime
import threading
import time

from neo4j import GraphDatabase


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')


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


def docker(*args, check=True):
    r = subprocess.run(['docker'] + list(args), capture_output=True, text=True)
    if check and r.returncode != 0:
        raise RuntimeError(f"docker {' '.join(args)}: {r.stderr.strip()}")
    return r


def wait_neo4j(url, user, password, wait_s=600):
    t = time.time()
    while True:
        try:
            d = GraphDatabase.driver(url, auth=(user, password))
            d.verify_connectivity()
            return d
        except Exception as e:
            if time.time() - t > wait_s:
                raise RuntimeError(f"Neo4j did not answer within {wait_s} s: {e}")
            time.sleep(5)


def expected_size(run_dir, csv_dir):
    """nodes and edges of the run (run_summary.json, in the run folder or in its graph/ subfolder)"""
    for p in (os.path.join(run_dir, 'run_summary.json'), os.path.join(csv_dir, 'run_summary.json')):
        if os.path.exists(p):
            g = json.load(open(p)).get('graph', {})
            rep = g.get('connectivity_report', {})
            n = g.get('nodes', rep.get('Nodes'))
            m = g.get('edges', rep.get('Edges'))
            return (int(str(n).replace(',', '')) if n is not None else None,
                    int(str(m).replace(',', '')) if m is not None else None)
    return None, None


def run_dir_of(csv_dir):
    """folder of the run (results/<area>/<run>) for a CSV folder (the run folder itself or its graph/ subfolder)"""
    return os.path.dirname(csv_dir) if os.path.basename(csv_dir) == 'graph' else csv_dir


def main():
    p = argparse.ArgumentParser(description='Timed bulk import (neo4j-admin database import full) of the CSV '
                                            'files fullgraph_nodes.csv and fullgraph_rels.csv of every run folder.')
    p.add_argument('runs', nargs='+', help='folders with fullgraph_nodes.csv and fullgraph_rels.csv')
    p.add_argument('--container', required=True, help='Docker container of Neo4j')
    p.add_argument('--data-dir', required=True, help='host folder mounted as /data in the Neo4j container')
    p.add_argument('--neo4j-url', default='bolt://localhost:7687')
    p.add_argument('--neo4j-user', default='neo4j')
    p.add_argument('--results', default='bulk_import_results.csv', help='summary of all runs (CSV)')
    a = p.parse_args()
    password = os.environ.get('NEO4J_PASSWORD')
    if not password:
        p.error('set NEO4J_PASSWORD')

    image = docker('inspect', '-f', '{{.Config.Image}}', a.container).stdout.strip()
    user = docker('inspect', '-f', '{{.Config.User}}', a.container).stdout.strip()
    env = docker('inspect', '-f', '{{range .Config.Env}}{{println .}}{{end}}', a.container).stdout.splitlines()
    mem_env = [e for e in env if 'memory' in e.lower()]
    print(f"Container {a.container}: image {image}, user [{user}], {mem_env}")

    csv_dirs = [os.path.abspath(d) for d in a.runs]
    print(f"{len(csv_dirs)} runs with CSV files")

    rows = []
    for csv_dir in csv_dirs:
        run_dir = run_dir_of(csv_dir)
        out_json = os.path.join(run_dir, 'bulk_import.json')
        if os.path.exists(out_json):
            print(f"skipped (already imported): {run_dir}")
            rows.append(json.load(open(out_json)))
            continue
        print(f"\n=== {run_dir}")
        exp_n, exp_m = expected_size(run_dir, csv_dir)
        rec = {'run': run_dir, 'image': image, 'user': user, 'neo4j_memory_env': mem_env,
               'expected_nodes': exp_n, 'expected_relationships': exp_m}

        docker('stop', a.container)
        docker('rm', '-f', 'bulk_import_tmp', check=False)
        cmd = ['run', '-d', '--name', 'bulk_import_tmp']
        if user:
            cmd += ['--user', user]
        cmd += ['-v', f'{a.data_dir}:/data', '-v', f'{csv_dir}:/import', image,
                'neo4j-admin', 'database', 'import', 'full',
                '--nodes=RoadJunction=/import/fullgraph_nodes.csv',
                '--relationships=/import/fullgraph_rels.csv',
                '--report-file=/import/import.report',
                '--overwrite-destination=true', 'neo4j']
        rec['command'] = 'docker ' + ' '.join(cmd)
        rec['start_utc'] = utc_now()
        t0 = time.time()
        docker(*cmd)
        mon = ContainerMemoryMonitor('bulk_import_tmp', interval=0.5)
        code = int(docker('wait', 'bulk_import_tmp').stdout.strip() or -1)
        wall = time.time() - t0
        mem = mon.stop()
        rec['end_utc'] = utc_now()
        log = docker('logs', 'bulk_import_tmp', check=False)
        text = log.stdout + log.stderr
        open(os.path.join(run_dir, 'bulk_import.log'), 'w').write(text)
        docker('rm', '-f', 'bulk_import_tmp', check=False)
        m = re.search(r'IMPORT DONE in\s+(.+?)\.\s', text)
        rec.update({'exit_code': code, 'import_wall_seconds': round(wall, 3),
                    'import_done_reported': m.group(1) if m else None,
                    'import_container_peak_gb': mem.get('neo4j_container_peak_gb'),
                    'memory_method': mem.get('neo4j_memory_method')})

        docker('start', a.container)
        d = wait_neo4j(a.neo4j_url, a.neo4j_user, password)
        with d.session() as s:
            n = s.run("MATCH (n:RoadJunction) RETURN count(n)").single()[0]
            r = s.run("MATCH (:RoadJunction)-[x:ROUTE]->(:RoadJunction) RETURN count(x)").single()[0]
        d.close()
        rec.update({'imported_nodes': n, 'imported_relationships': r,
                    'counts_match': (n == exp_n and r == exp_m) if exp_n is not None else None,
                    'outcome': 'C' if code == 0 and n > 0 else 'F'})
        json.dump(rec, open(out_json, 'w'), indent=2)
        print(f"exit {code} | wall {wall:.2f} s | neo4j-admin: {rec['import_done_reported']} | "
              f"nodes {n} (expected {exp_n}) | relationships {r} (expected {exp_m}) | "
              f"memory {rec['import_container_peak_gb']} GB")
        if code != 0:
            print(text[-3000:])
        rows.append(rec)

    keys = ['run', 'outcome', 'import_wall_seconds', 'import_done_reported', 'import_container_peak_gb',
            'imported_nodes', 'expected_nodes', 'imported_relationships', 'expected_relationships', 'counts_match',
            'exit_code', 'start_utc', 'end_utc']
    with open(a.results, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)
    print(f"\n{a.results}")


if __name__ == '__main__':
    main()

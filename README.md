# Scalable Multi-Layer Graph Framework for Road Network Analysis and Disruption Simulation

*A Scalable Multi-Layer Graph Framework for Road Network Analysis and Disruption Simulation*.

The framework builds, from OpenStreetMap (OSM) data, a multi-layer graph of a study area: the road network
(primal graph), the points of interest (POIs) linked to the road network, and the dual graph of the roads. The
road network and the POIs of a large area are built cell by cell in parallel worker processes on a single machine,
and all layers are written as CSV files in the input format of the Neo4j bulk importer (`neo4j-admin import`).
The dual graphs are analysed (centrality, clustering, assortativity, communities, power-law test) and used to
simulate road closures, with routing on the primal graph.

## Contents

| Folder | Script | What it does |
|---|---|---|
| `Road Network` | `road_network_parallel.py` | Cell-based parallel construction of the road network graph (primal graph) |
| | `road_network_sequential.py` | Same construction, one cell after the other in a single process |
| | `road_network_single_request.py` | Road network graph of the same area with a single OSMnx request, from an Overpass server or a local OSM file, stored as CSV files for the bulk importer or in Neo4j |
| | `road_network_local_file.py` | Single OSMnx graph built from a local `.osm.pbf` file (osmium), GraphML file |
| | `compare_with_single_request.py` | Compares the cell-based graph with the single-request graph (nodes, directed edges, attributes, shortest paths) |
| `POI Integration` | `poi_parallel.py` | POIs downloaded cell by cell in parallel worker processes and linked to the road network (rules R1, R2, R3) |
| | `poi_sequential.py` | Same POI layer, one cell after the other in a single process |
| | `poi_long_links.py` | Length of the POI links, links and POIs above given distances |
| | `poi_barrier_check.py` | Share of the POI links whose straight line crosses a barrier mapped in OSM |
| `Dual Graph` | `dual_graph.py` | Dual graphs: name-based (main), name_split and stroke-based (COINS, momepy) |
| `Neo4j` | `neo4j_road_network.py` | Road network written cell by cell into Neo4j (transactional writes) |
| | `neo4j_poi_import.py` | POI layer written cell by cell into Neo4j |
| | `neo4j_post_import.py` | Labels, locations, distances, driveable flag, indexes and spatial layer after `neo4j-admin import` |
| | `bulk_import.py` | Timed bulk import (`neo4j-admin database import full`) of the road network CSV files of one or more runs |
| `Analysis` | `dual_metrics.py` | Structural metrics of a dual graph |
| | `dual_closures.py` | Road closure scenarios and routing on origin-destination pairs |
| | `compare_dual_graphs.py` | Comparison of the three dual graphs of a city (road length, centralities) |
| | `od_endpoint_check.py` | Splits the pairs without a path into pairs with an end point on a closed road and separated pairs |
| `Benchmark` | `scaling_benchmark.py` | Construction time and memory with different numbers of worker processes |
| | `cell_overlap_benchmark.py` | Construction time, memory and duplicated work for different cell sizes and overlaps |
| | `compare_csv_rows.py` | Checks that two CSV files have the same columns and rows (any order) |

## Requirements

* Python 3.13 and the packages of `requirements.txt` (`pip install -r requirements.txt`).
  Versions used for the paper: OSMnx 2.0.2, NetworkX 3.7, pandas 3.1.0, NumPy 2.2.4, SciPy 1.15.3,
  python-igraph 1.0.0, powerlaw 2.0.0, momepy 1.0.0.
* An Overpass API server. The paper uses a local Overpass server with a snapshot of the OSM data of Italy, so that
  all runs use the same data. Without `--overpass-url` the scripts use the public Overpass API with the OSMnx
  defaults.
* `osmium-tool` (installed or in a Docker container), only for a local OSM file
  (`road_network_single_request.py --source file`, `road_network_local_file.py`).
* Neo4j 5 with the APOC, Graph Data Science and Spatial plugins, only for the scripts of `Neo4j`, for
  `road_network_single_request.py --storage neo4j` and for loading the CSV files into a database. `bulk_import.py`
  and the memory measurement of the Neo4j server (`--neo4j-container`) use Neo4j in Docker.

## Study areas of the paper

| Area | Centre (lat, lon) | D (km) | Road network cells: size / overlap (km) | POI cells (km) |
|---|---|---|---|---|
| Modena | 44.64588, 10.92557 | 5 | 2 / 1 | 5 |
| Rome | 41.9028, 12.4964 | 18.5 | 5 / 2 | 5 |
| Po Delta | 44.507836, 11.883350 | 80 | 5 / 2 | 5 |

The study area is the square of side 2D around the centre (bounding box, as in a single OSMnx request with
`dist_type='bbox'`). The paper uses 16 worker processes.

## How to run

Replace `URL` with the address of the Overpass interpreter (e.g. `http://localhost:12351/api/interpreter`); without
`--overpass-url` the public Overpass API is used. The Neo4j password is read from the environment variable
`NEO4J_PASSWORD` (`export NEO4J_PASSWORD=...`), except for `neo4j_poi_import.py` and `neo4j_post_import.py`
(`--neo4jpwd`).

### 1. Road network graph

```shell
cd "Road Network"
printf "5\n2\n" | python3 road_network_parallel.py --latitude 41.9028 --longitude 12.4964 --distance 18.5 \
    --area Rome --output rome_cell --overpass-url URL --workers 16
```

The script asks for the cell size and the overlap in km (here 5 and 2, given through `printf`). A cell whose
request fails is retried up to `--max-retries` times (default 10, pause `--retry-pause` s); a cell that still fails
is skipped and tried again, with the same number of retries, after the other cells and before the merge. If a cell
still fails, the run stops before the merge. An interrupted run can be restarted with the same command and
continues from the completed cells.

Output: `fullgraph_nodes.csv` and `fullgraph_rels.csv` (road junctions and road segments, in the input format of
`neo4j-admin import`), `connectivity_report.txt`, `run_summary.json` (settings, phases, memory, outcome, errors),
`cell_errors.csv` (every failed attempt of a cell), `diagnostics.txt` (times of the phases, memory),
`cell_timings.csv`.

Single request on the same area (reference graph) and comparison:

```shell
python3 road_network_single_request.py --area Rome --latitude 41.9028 --longitude 12.4964 --distance-km 18.5 \
    --source overpass --overpass-url URL --storage networkx --output-dir rome_single \
    --output-file rome_single.graphml
python3 compare_with_single_request.py --cell-nodes rome_cell/fullgraph_nodes.csv --cell-rels rome_cell/fullgraph_rels.csv \
    --single-graphml rome_single.graphml --pairs 500 --report rome_comparison.txt
```

`road_network_single_request.py` makes the same OSMnx call as a single request (centre, D, `simplify=False`, highway
filter, largest weakly connected component). The script does not repeat a failed request (OSMnx itself repeats
a request after HTTP 429 or 504): the outcome is reported as it is (`run_summary.json`, with the failed sub-query
of OSMnx).

* `--source overpass`: Overpass server (`--overpass-url`, or the public Overpass API without it);
  `--source file`: local OSM file (`--pbf FILE`; osmium extract of the study area plus 2 km and osmium
  tags-filter; with `--docker-container NAME --docker-mount HOST:INSIDE` osmium runs in a Docker container).
* `--storage networkx`: CSV files `fullgraph_nodes.csv` and `fullgraph_rels.csv` in the input format of
  `neo4j-admin import` (load them with `Neo4j/bulk_import.py`);
  `--storage neo4j`: GraphML file in the Neo4j import folder (`--neo4j-import-dir`), loaded with
  `apoc.import.graphml`, then labels, location, distance and driveable flag in Neo4j
  (`--neo4j-url bolt://localhost:7687 --neo4j-user neo4j`).
* `--output-file`: also writes the graph as a GraphML file, after the time measurement (reference graph of
  `compare_with_single_request.py`).

Single OSMnx graph from a local OSM file, written as GraphML (reference graph of the Po Delta):

```shell
python3 road_network_local_file.py --pbf italy.osm.pbf --latitude 44.507836 --longitude 11.883350 --distance 80000 \
    --work-dir podelta_local_file
```

`road_network_local_file.py` takes the distance in metres.

### 2. POI layer

```shell
cd "POI Integration"
python3 poi_parallel.py --nodes-csv "../Road Network/rome_cell/fullgraph_nodes.csv" \
    --rels-csv "../Road Network/rome_cell/fullgraph_rels.csv" --output rome_poi \
    --latitude 41.9028 --longitude 12.4964 --distance 18.5 --area-size 5 --overpass-url URL --workers 16
python3 poi_long_links.py --area Rome=rome_poi --output poi_long_links
python3 poi_barrier_check.py --overpass-url URL --area Rome=rome_poi --output poi_barrier_check
```

Output: `combined_nodes.csv` and `combined_edges.csv` (road network, POIs, OSM ways, tags; relationships ROUTE,
NEAR, PART_OF, TAGS) and `poi_paper_results.txt`. Each POI is linked to the driveable road junctions within 100 m
(R1); a POI without such a junction is linked to the nearest non-driveable junction (R2) and then to the nearest
driveable junction (R3). Driveable junctions are the junctions of the largest strongly connected component of
the driveable network.

### 3. Dual graphs

```shell
cd "Dual Graph"
python3 dual_graph.py -n "../Road Network/rome_cell/fullgraph_nodes.csv" \
    -r "../Road Network/rome_cell/fullgraph_rels.csv" -o rome_dual --split-gap 2000
```

Parameters of the paper: roundabouts followed up to 50 hops, unnamed segments up to 500 hops (defaults), pieces of
the same name more than 2 km apart split in the name_split graph, COINS angle threshold 0 (default).

Output: `rome_dual/` (name-based), `rome_dual/name_split/`, `rome_dual/strokes/`, each with `dual_nodes.csv` and
`dual_edges.csv`; `edge_keys.csv` (road of every primal edge in the three graphs); `name_pieces.csv`;
`dual_report.txt`.

### 4. Neo4j

The CSV files have the headers of the Neo4j bulk importer (`:ID`, `:START_ID`, `:END_ID`, `:TYPE`). Load
`combined_nodes.csv` and `combined_edges.csv` (and, for the dual graph, `dual_nodes.csv` and `dual_edges.csv`)
into an empty database with `neo4j-admin database import full`, then run the post-import step:

```shell
python3 Neo4j/neo4j_post_import.py --neo4jURL bolt://localhost:7687 --neo4juser neo4j --neo4jpwd PASSWORD
```

Timed bulk import of the road network CSV files of one or more runs (Neo4j in Docker; the Neo4j container is
stopped during the import and started again, and the numbers of nodes and relationships are checked):

```shell
python3 Neo4j/bulk_import.py "Road Network/rome_cell" --container NEO4J_CONTAINER --data-dir NEO4J_DATA_FOLDER
```

`--data-dir` is the host folder mounted as `/data` in the Neo4j container. Output: `bulk_import.json`,
`bulk_import.log` and `import.report` in every run folder, and `bulk_import_results.csv`.

Road network written cell by cell into Neo4j (each cell is loaded with `apoc.import.graphml`, processed and
exported, the database is cleared before the next cell; the merged graph is written as CSV files for the bulk
importer); same retries of the cells as `road_network_parallel.py`:

```shell
printf "5\n2\n" | python3 Neo4j/neo4j_road_network.py --latitude 41.9028 --longitude 12.4964 --distance 18.5 \
    --neo4jURL bolt://localhost:7687 --neo4juser neo4j --area Rome --results-dir rome_neo4j \
    --import-folder NEO4J_IMPORT_FOLDER --overpass-url URL
```

`neo4j_poi_import.py` writes the POI layer cell by cell into a running database.

### 5. Analysis

```shell
cd Analysis
python3 dual_metrics.py --dual-dir "../Dual Graph/rome_dual" --label "Rome name" --output analysis/rome_name --bootstrap 2500
python3 dual_closures.py --nodes-csv "../Road Network/rome_cell/fullgraph_nodes.csv" \
    --rels-csv "../Road Network/rome_cell/fullgraph_rels.csv" --edge-keys "../Dual Graph/rome_dual/edge_keys.csv" \
    --dual-dir "../Dual Graph/rome_dual" --key name --label "Rome name" --output analysis/rome_name_closures --per-origin 50
python3 od_endpoint_check.py --nodes-csv "../Road Network/rome_cell/fullgraph_nodes.csv" \
    --rels-csv "../Road Network/rome_cell/fullgraph_rels.csv" --edge-keys "../Dual Graph/rome_dual/edge_keys.csv" \
    --key name --closures analysis/rome_name_closures
```

For the name_split and stroke-based graphs use `--dual-dir .../rome_dual/name_split --key name_split` and
`--dual-dir .../rome_dual/strokes --key stroke`. `compare_dual_graphs.py` compares the three graphs of a city
(`--metrics` with the output folders of `dual_metrics.py`).

`dual_closures.py` runs the closure scenarios of the paper: closures of the top and bottom 2-50% of the roads by
PageRank (RCS1, RCS2); closures with the same removed length (1, 2, 5, 10, 20% of the network length) by
PageRank, betweenness, degree, lowest PageRank and in random order (10 repetitions); closure of a 1 km section of
the five roads with the highest PageRank and of the whole road. Routing is done on the primal graph on 5,000
origin-destination pairs (100 random origins with 50 destinations each, seed 42), with shortest paths by length
and fastest paths by travel time (speed from the OSM `maxspeed` tag, or the mean known speed of the same road
type).

### 6. Benchmarks

```shell
cd Benchmark
python3 scaling_benchmark.py --latitude 44.507836 --longitude 11.883350 --distance 80 --area-size 5 --overlap 2 \
    --overpass-url URL --output-base scaling --workers 1 2 4 8 16 32 --repeats 3
python3 cell_overlap_benchmark.py --latitude 41.9028 --longitude 12.4964 --distance 18.5 \
    --combinations 5:2 5:1 5:0 10:2 2:1 --workers 16 --repeats 3 --overpass-url URL --output-base cell_overlap
```

Both run `road_network_parallel.py`. The times of the scaling and overlap tables of the paper include the bulk
import of the final CSV files into Neo4j (`Neo4j/bulk_import.py`).

### 7. Construction strategies

Each configuration was run once on the same machine; the total time ends when the graph is stored in Neo4j.

* Single request, NetworkX: `road_network_single_request.py --storage networkx`, then `Neo4j/bulk_import.py`
  on its output folder (the import time is added).
* Single request, Neo4j: `road_network_single_request.py --storage neo4j`.
* Cell-based, NetworkX: `road_network_parallel.py` (`--workers 1` or `--workers 16`), then `Neo4j/bulk_import.py`
  (the import time is added).
* Cell-based, Neo4j: `Neo4j/neo4j_road_network.py` (one process), then `Neo4j/bulk_import.py` on the import folder
  (the import time is added).
* Data source: local Overpass server (`--overpass-url URL`), local OSM file (`--source file --pbf FILE`, single
  request only), or the public Overpass API (no `--overpass-url`).

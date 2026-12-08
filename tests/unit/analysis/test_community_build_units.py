"""File communities that follow the declared build units (``graph.communities``).

The fixture is the one from #5775: modules ``a`` and ``b`` hold components
``a1..a3`` and ``b1..b3``, each slice ``aN -> bN`` linked, and ``acommon`` a
library every ``a`` component links. Modularity merges ``a1..a3`` through
``acommon``; the build declares seven targets, and those are the communities.
"""

from __future__ import annotations

import networkx as nx
import pytest

from repowise.core.analysis.communities import (
    community_source,
    file_community_input,
    place_file_communities,
    production_community_input,
    split_file_nodes,
    unit_partition,
)
from repowise.core.build_units import BuildUnit, BuildUnitIndex
from repowise.core.ingestion.graph.builder import GraphBuilder

COMPONENTS = ("a1", "a2", "a3", "acommon", "b1", "b2", "b3")


def _root(component: str) -> str:
    return f"{component[0]}/{component}"


def _files(component: str) -> list[str]:
    root = _root(component)
    return [f"{root}/src/{component}.cpp", f"{root}/src/{component}_impl.cpp", f"{root}/{component}.h"]


def _unit(component: str, root: str | None = None, deps: tuple[str, ...] = ()) -> BuildUnit:
    root = _root(component) if root is None else root
    manifest = f"{root}/CMakeLists.txt" if root else "CMakeLists.txt"
    return BuildUnit(
        id=f"cmake:{component}",
        ecosystem="cmake",
        name=component,
        root=root,
        manifest=manifest,
        source="cmake",
        deps=tuple(f"cmake:{d}" for d in deps),
    )


def _units() -> list[BuildUnit]:
    units = [_unit("acommon")]
    for n in "123":
        units.append(_unit(f"a{n}", deps=("acommon", f"b{n}")))
        units.append(_unit(f"b{n}"))
    return units


def _graph(extra_edges: list[tuple[str, str]] = ()) -> nx.DiGraph:
    graph = nx.DiGraph()
    for component in COMPONENTS:
        src, impl, header = _files(component)
        for path in (src, impl, header):
            graph.add_node(path, node_type="file", language="cpp", is_test=False)
        graph.add_edge(src, header, edge_type="imports")
        graph.add_edge(impl, header, edge_type="imports")
    common_header = _files("acommon")[2]
    for n in "123":
        a_src, a_impl, _ = _files(f"a{n}")
        graph.add_edge(a_src, common_header, edge_type="imports")
        graph.add_edge(a_impl, common_header, edge_type="imports")
        graph.add_edge(a_src, _files(f"b{n}")[2], edge_type="imports")
    for u, v in extra_edges:
        for node in (u, v):
            if node not in graph:
                graph.add_node(node, node_type="file", language="cpp", is_test=False)
        graph.add_edge(u, v, edge_type="imports")
    return graph


def _index(graph: nx.DiGraph, units: list[BuildUnit] | None = None, explicit=None) -> BuildUnitIndex:
    return BuildUnitIndex.from_units(units or _units(), list(graph.nodes), explicit)


def _place(graph: nx.DiGraph, index: BuildUnitIndex, source: str = "build"):
    files = split_file_nodes(graph)
    units = unit_partition(files, index, source)
    return units, place_file_communities(graph, files=files, units=units)


def _groups(assignment: dict[str, int]) -> list[list[str]]:
    out: dict[int, list[str]] = {}
    for node, cid in assignment.items():
        out.setdefault(cid, []).append(node)
    return sorted(sorted(members) for members in out.values())


def test_each_build_unit_is_one_community_named_after_it() -> None:
    graph = _graph()
    _, (assignment, info, algorithm, _) = _place(graph, _index(graph))

    assert _groups(assignment) == sorted(sorted(_files(c)) for c in COMPONENTS)
    assert sorted(ci.label for ci in info.values()) == sorted(COMPONENTS)
    assert algorithm == "cmake"
    # acommon stays acommon: its three users are three communities, not one named a2.
    by_label = {ci.label: ci for ci in info.values()}
    assert by_label["acommon"].members == sorted(_files("acommon"))


def test_detect_ignores_the_units() -> None:
    graph = _graph()
    files = split_file_nodes(graph)
    assert unit_partition(files, _index(graph), "detect") is None


def test_header_several_targets_declare_goes_to_the_unit_its_links_are_in() -> None:
    shared = "a/include/shared.h"
    graph = _graph([(_files("a2")[0], shared), (_files("a2")[1], shared), (_files("a1")[0], shared)])
    index = _index(graph, explicit={shared: ["cmake:a1", "cmake:a2"]})
    units, (assignment, _, _, _) = _place(graph, index)

    assert units.owner[shared] == "cmake:a2"
    assert assignment[shared] == assignment[_files("a2")[0]]


def test_tied_header_goes_to_the_lower_unit_id() -> None:
    shared = "a/include/shared.h"
    graph = _graph([(_files("a2")[0], shared), (_files("a1")[0], shared)])
    index = _index(graph, explicit={shared: ["cmake:a2", "cmake:a1"]})
    units, _ = _place(graph, index)
    assert units.owner[shared] == "cmake:a1"


def test_files_outside_every_unit_keep_detection() -> None:
    gen, emit = "tools/gen/gen.py", "tools/gen/emit.py"
    graph = _graph([(gen, emit)])
    graph.nodes[gen]["language"] = graph.nodes[emit]["language"] = "python"
    _, (assignment, _, algorithm, _) = _place(graph, _index(graph))

    assert assignment[gen] == assignment[emit]
    assert {assignment[gen]} & {assignment[_files(c)[0]] for c in COMPONENTS} == set()
    assert algorithm.split("+")[0] == "cmake"
    assert algorithm.split("+")[1] in {"leiden", "louvain"}


def test_unit_at_the_repo_root_divides_nothing() -> None:
    main, cli = "main.cpp", "cli.cpp"
    graph = _graph([(main, cli), (main, _files("a1")[2])])
    index = _index(graph, [*_units(), _unit("app", root="")])
    units, (assignment, info, _, _) = _place(graph, index)

    assert main not in units.owner and cli not in units.owner
    assert "app" not in {ci.label for ci in info.values()}
    assert assignment[main] == assignment[cli]


def test_a_declared_unit_is_never_split_by_the_size_cap() -> None:
    # Two loosely joined cliques of 20 files in one target: detection would
    # split the 40-file community (cap: 30% of 47 production files).
    graph = _graph()
    big = [f"c/big/src/f{i}.cpp" for i in range(40)]
    for half in (big[:20], big[20:]):
        for i, u in enumerate(half):
            for v in half[i + 1 :]:
                graph.add_edge(u, v, edge_type="imports")
    graph.add_edge(big[0], big[20], edge_type="imports")
    for node in big:
        graph.nodes[node].update(node_type="file", language="cpp", is_test=False)
    index = _index(graph, [*_units(), _unit("big", root="c/big")])
    _, (assignment, info, _, _) = _place(graph, index)

    assert len({assignment[node] for node in big}) == 1
    assert info[assignment[big[0]]].label == "big"


def test_test_files_join_the_unit_they_link_to() -> None:
    test = "b/b1/tests/test_b1.cpp"
    graph = _graph([(test, _files("b1")[2])])
    graph.nodes[test]["is_test"] = True
    _, (assignment, _, _, _) = _place(graph, _index(graph))
    assert assignment[test] == assignment[_files("b1")[0]]


def test_auto_reads_units_owning_half_the_production_files() -> None:
    graph = _graph()
    files = split_file_nodes(graph)
    assert unit_partition(files, _index(graph), "auto") is not None


def test_auto_detects_when_units_own_too_little() -> None:
    graph = _graph([(f"tools/t{i}.py", f"tools/t{i + 1}.py") for i in range(30)])
    files = split_file_nodes(graph)
    index = _index(graph)
    assert unit_partition(files, index, "auto") is None
    # build follows the units it has, however few.
    assert unit_partition(files, index, "build") is not None


def test_auto_detects_with_a_single_unit() -> None:
    graph = _graph()
    files = split_file_nodes(graph)
    index = _index(graph, [_unit("everything", root="a")])
    assert unit_partition(files, index, "auto") is None
    assert unit_partition(files, index, "build") is not None


def test_no_build_units_detects() -> None:
    graph = _graph()
    files = split_file_nodes(graph)
    assert unit_partition(files, None, "build") is None
    assert unit_partition(files, BuildUnitIndex(), "auto") is None


def test_held_partition_keeps_the_unit_names() -> None:
    graph = _graph()
    units, (_, first_info, _, production) = _place(graph, _index(graph))
    files = split_file_nodes(graph)
    _, info, algorithm, reused = place_file_communities(
        graph, production=production, files=files, units=units
    )
    assert reused is production
    assert algorithm == "cmake"
    assert {cid: ci.label for cid, ci in info.items()} == {
        cid: ci.label for cid, ci in first_info.items()
    }


def test_a_file_changing_unit_changes_the_partition_input() -> None:
    graph = _graph()
    files = split_file_nodes(graph)
    index = _index(graph)
    moved = _index(graph, explicit={_files("a1")[2]: ["cmake:a2"]})
    before = unit_partition(files, index, "build")
    after = unit_partition(files, moved, "build")

    for key in (file_community_input, production_community_input):
        args = (graph, None, files) if key is file_community_input else (graph, files)
        old, new, plain = key(*args, units=before), key(*args, units=after), key(*args)
        assert old.signature != new.signature != plain.signature
        # A changed node, not a drifted edge: neither file kind reuses across it.
        assert old.nodes != new.nodes
        assert old.edges == new.edges


@pytest.mark.parametrize(
    ("config", "expected"),
    [
        ({}, "detect"),
        ({"graph": {}}, "detect"),
        ({"graph": {"communities": "build"}}, "build"),
        ({"graph": {"communities": "auto"}}, "auto"),
    ],
)
def test_community_source_reads_graph_communities(config, expected) -> None:
    assert community_source(config) == expected


@pytest.mark.parametrize("config", [{"graph": "build"}, {"graph": {"communities": "cmake"}}])
def test_community_source_refuses_what_it_cannot_hold(config) -> None:
    with pytest.raises(ValueError, match="graph"):
        community_source(config)


def _builder(repo, cache_dir, graph, index, source=None) -> GraphBuilder:
    builder = GraphBuilder(str(repo), centrality_cache_dir=cache_dir)
    builder._graph = graph
    builder.build_units = index
    builder.community_source = source
    return builder


def test_builder_reads_the_setting_from_the_repo_config(tmp_path) -> None:
    (tmp_path / ".repowise").mkdir()
    (tmp_path / ".repowise" / "config.yaml").write_text("graph:\n  communities: build\n")
    graph = _graph()
    builder = _builder(tmp_path, tmp_path / "cache", graph, _index(graph))

    builder.community_detection()
    assert builder._community_algo == "cmake"
    assert sorted(ci.label for ci in builder.community_info().values()) == sorted(COMPONENTS)


def test_builder_with_an_invalid_setting_detects(tmp_path) -> None:
    (tmp_path / ".repowise").mkdir()
    (tmp_path / ".repowise" / "config.yaml").write_text("graph:\n  communities: cmake\n")
    graph = _graph()
    builder = _builder(tmp_path, tmp_path / "cache", graph, _index(graph))

    builder.community_detection()
    assert builder._community_algo in {"leiden", "louvain"}


def test_builder_does_not_reuse_a_cached_partition_across_a_changed_owner(tmp_path) -> None:
    cache = tmp_path / "cache"
    graph = _graph()
    first = _builder(tmp_path, cache, graph, _index(graph), "build")
    first.community_detection()

    header = _files("a1")[2]
    moved = _index(graph, explicit={header: ["cmake:a2"]})
    second = _builder(tmp_path, cache, _graph(), moved, "build")
    assignment = second.community_detection()
    assert assignment[header] == assignment[_files("a2")[0]]

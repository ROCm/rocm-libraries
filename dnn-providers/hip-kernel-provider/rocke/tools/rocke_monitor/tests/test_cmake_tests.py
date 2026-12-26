# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""rkmon_lib/cmake_tests.py: the CTest entries CMake sources register, read without running CMake. Every example is
made up."""

import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from rkmon_lib import cmake_tests as ct  # noqa: E402


def entries(text: str, path: str = "k/tests/CMakeLists.txt") -> dict:
    """name -> Entry, for one file read alone."""
    return {e.name: e for e in ct.read(text, path).entries}


class TestLexer(unittest.TestCase):
    def test_commands_their_arguments_and_lines(self):
        text = (
            "# a comment that names add_test(x)\n"
            "#[[ a bracket comment\nadd_test(y) ]]\n"
            'set(A "q \\" d" [=[br]=] -Dx="a b" (n))\n'
            "my_helper  (1)\n"
        )
        cs = ct.commands(text)
        self.assertEqual([(c.name, c.line) for c in cs], [("set", 4), ("my_helper", 5)])
        self.assertEqual(
            [(a.text, a.kind) for a in cs[0].args],
            [
                ("A", "unquoted"),
                ('q \\" d', "quoted"),
                ("br", "bracket"),
                ('-Dx="a b"', "unquoted"),
                ("(", "unquoted"),
                ("n", "unquoted"),
                (")", "unquoted"),
            ],
        )

    def test_split_list_keeps_escaped_semicolons(self):
        self.assertEqual(ct.split_list("a;b\\;c;;d"), ["a", "b;c", "d"])
        self.assertEqual(ct.split_list(""), [])


class TestValues(unittest.TestCase):
    def test_the_files_own_variables_expand_and_others_stay_references(self):
        e = entries(
            'set(P prog)\nset(L "x;y")\nadd_test(NAME t COMMAND ${P} ${L} "${L}" ${NOT_SET_HERE} "" -k "a b")\n'
        )["t"]
        self.assertEqual(
            e.command, ["prog", "x", "y", "x;y", "${NOT_SET_HERE}", "", "-k", "a b"]
        )

    def test_cache_entries_and_options_stay_references(self):
        es = entries(
            'set(KIT_T 60 CACHE STRING "t")\noption(KIT_GPU "g" ON)\n'
            "add_test(NAME c COMMAND p --timeout=${KIT_T})\nif(KIT_GPU)\n  add_test(g p)\nendif()\n"
        )
        self.assertEqual(es["c"].command, ["p", "--timeout=${KIT_T}"])
        self.assertEqual(es["g"].conditions, ("KIT_GPU",))

    def test_list_and_string_operations(self):
        e = entries(
            "set(F test_a.py test_b.py helper.py)\n"
            'list(FILTER F INCLUDE REGEX "^test_")\n'
            "list(TRANSFORM F PREPEND sub/)\n"
            "list(APPEND F sub/test_c.py)\n"
            "list(REMOVE_ITEM F sub/test_b.py)\n"
            'string(REPLACE ".py" "" N "${F}")\n'
            'string(TOUPPER "${N}" U)\n'
            'add_test(NAME l COMMAND p ${F} "${U}")\n'
        )["l"]
        self.assertEqual(
            e.command, ["p", "sub/test_a.py", "sub/test_c.py", "SUB/TEST_A;SUB/TEST_C"]
        )

    def test_transform_writes_its_output_variable_and_keeps_to_its_selector(self):
        e = entries(
            "set(F a.py b.py c.py)\n"
            'list(TRANSFORM F PREPEND "\\"d/" OUTPUT_VARIABLE Q)\n'
            "list(TRANSFORM F APPEND .bak AT 0 -1)\n"
            'list(TRANSFORM F TOUPPER REGEX "^b")\n'
            "set(G w x y z)\n"
            "list(TRANSFORM G REPLACE ^ + FOR 1 2)\n"
            "add_test(NAME o COMMAND p ${F} ${Q} ${G})\n"
        )["o"]
        self.assertEqual(
            e.command,
            ["p", "a.py.bak", "B.PY", "c.py.bak", '"d/a.py', '"d/b.py', '"d/c.py']
            + ["w", "+x", "+y", "z"],
        )

    def test_labels_split_on_semicolons(self):
        e = ct.Entry("n", "p", 1, [], {"LABELS": "a;b\\;c"})
        self.assertEqual(e.labels, ["a", "b", "c"])
        self.assertEqual(ct.Entry("n", "p", 1, []).labels, [])


class TestConditions(unittest.TestCase):
    def test_an_undecided_condition_runs_every_branch_and_is_kept(self):
        es = entries(
            "if(WIN32)\n add_test(a p)\nelseif(MY_OPT)\n add_test(b p)\nelse()\n add_test(c p)\nendif()\n"
        )
        self.assertEqual(
            {n: e.conditions for n, e in es.items()},
            {
                "a": ("WIN32",),
                "b": ("NOT (WIN32)", "MY_OPT"),
                "c": ("NOT (WIN32)", "NOT (MY_OPT)"),
            },
        )

    def test_a_condition_the_file_decides_takes_its_branch(self):
        es = entries(
            "set(MODE fast)\nset(L a b)\n"
            'if(MODE STREQUAL "fast" AND (b IN_LIST L OR WIN32))\n add_test(a p)\nelse()\n add_test(b p)\nendif()\n'
            'if(MODE MATCHES "^sl")\n add_test(c p)\nendif()\n'
            "if(DEFINED MODE AND NOT 0 AND 2 GREATER 1 AND 1.10 VERSION_GREATER 1.9)\n add_test(d p)\nendif()\n"
            "unset(MODE)\nif(DEFINED MODE)\n add_test(e p)\nendif()\n"
        )
        self.assertEqual({n: e.conditions for n, e in es.items()}, {"a": (), "d": ()})

    def test_a_variable_an_undecided_branch_sets_keeps_its_conditions(self):
        es = entries(
            'set(TOOL_ENV "")\nset(LEVEL 1)\n'
            'if(TARGET tool AND NOT WIN32)\n set(TOOL_ENV "PATH=x")\n set(TOOL_ENV "${TOOL_ENV};A=1")\n'
            " set(LEVEL 2)\nendif()\n"
            "if(TOOL_ENV)\n add_test(a p)\nelse()\n add_test(b p)\nendif()\n"
            'if(NOT "${TOOL_ENV}" STREQUAL "")\n add_test(c p)\nendif()\n'
            "if(LEVEL)\n add_test(d p)\nendif()\n"
            "if(TARGET tool AND NOT WIN32)\n if(TOOL_ENV)\n  add_test(e p)\n endif()\nendif()\n"
        )
        where = "TARGET tool AND NOT WIN32"
        self.assertEqual(
            {n: e.conditions for n, e in es.items()},
            {
                "a": (where,),
                "b": (f"NOT ({where})",),
                "c": (where,),
                "d": (),
                "e": (where,),
            },
        )

    def test_a_forced_condition_decides_as_one_configuration_would(self):
        text = (
            'set(TOOL_ENV "")\nif(TARGET tool AND NOT WIN32)\n set(TOOL_ENV "A=1")\nelseif(WIN32)\n add_test(w p)\n'
            "endif()\nif(TOOL_ENV)\n add_test(a p)\nelse()\n add_test(b p)\nendif()\nif(MY_OPT)\n add_test(o p)\n"
            "endif()\n"
        )
        where = "TARGET tool AND NOT WIN32"

        def conditions(forced: dict | None) -> dict:
            got = ct.scan({"k/tests/CMakeLists.txt": text}, forced).entries
            return {e.name: e.conditions for e in got}

        self.assertEqual(
            conditions(None),
            {
                "w": (f"NOT ({where})", "WIN32"),
                "a": (where,),
                "b": (f"NOT ({where})",),
                "o": ("MY_OPT",),
            },
        )
        self.assertEqual(
            conditions({where: False}), {"w": ("WIN32",), "b": (), "o": ("MY_OPT",)}
        )
        self.assertEqual(
            conditions({f"NOT ({where})": False}), {"a": (), "o": ("MY_OPT",)}
        )
        self.assertEqual(conditions({"MY_OPT": True, where: True}), {"a": (), "o": ()})


class TestLoops(unittest.TestCase):
    def test_foreach_over_a_list_and_a_range_with_continue_and_break(self):
        es = entries(
            "set(FILES test_a.py test_b.py test_c.py)\n"
            "foreach(f IN LISTS FILES)\n"
            ' if(f STREQUAL "test_b.py")\n  continue()\n endif()\n'
            " add_test(NAME run_${f} COMMAND py ${f})\n"
            "endforeach()\n"
            "foreach(i RANGE 1 5 2)\n add_test(n${i} p)\n if(i EQUAL 3)\n  break()\n endif()\nendforeach()\n"
        )
        self.assertEqual(list(es), ["run_test_a.py", "run_test_c.py", "n1", "n3"])
        self.assertEqual(es["run_test_c.py"].command, ["py", "test_c.py"])

    def test_while_runs_while_its_condition_holds_and_an_undecided_one_once(self):
        es = entries(
            'set(L "")\nset(N 0)\n'
            "while(N LESS 2)\n add_test(w${N} p)\n list(APPEND L x)\n list(LENGTH L N)\nendwhile()\n"
            "while(MORE)\n add_test(u p)\nendwhile()\n"
        )
        self.assertEqual(list(es), ["w0", "w1", "u"])
        self.assertEqual(es["u"].conditions, ("MORE",))


class TestFunctions(unittest.TestCase):
    FILES = {
        "k/cmake/Helpers.cmake": (
            "function(kit_test name)\n"
            '  cmake_parse_arguments(PARSE_ARGV 1 ARG "GPU" "TIMEOUT" "FILES")\n'
            "  add_test(NAME ${name} COMMAND ${KIT_PY} ${ARG_FILES})\n"
            "  if(ARG_GPU)\n"
            "    set_tests_properties(${name} PROPERTIES LABELS gpu RESOURCE_LOCK ${KIT_GPU_LOCK})\n"
            "  endif()\n"
            "  if(DEFINED ARG_TIMEOUT)\n"
            "    set_tests_properties(${name} PROPERTIES TIMEOUT ${ARG_TIMEOUT})\n"
            "  endif()\n"
            "  set(leaked yes)\n"
            "  set(kept yes PARENT_SCOPE)\n"
            "endfunction()\n"
            "macro(kit_flag)\n  set(from_macro yes)\nendmacro()\n"
            "function(kit_loop)\n  kit_loop()\nendfunction()\n"
        ),
        "k/tests/CMakeLists.txt": (
            "set(T ${KIT_TIMEOUT})\n"
            "kit_test(kit_cpu\n  FILES test_a.py test_b.py\n  TIMEOUT ${T})\n"
            "kit_test(kit_gpu GPU FILES test_g.py)\n"
            "if(leaked)\n  add_test(leak p)\nendif()\n"
            "if(kept)\n  add_test(kept p)\nendif()\n"
            "kit_flag()\nif(from_macro)\n  add_test(macro p)\nendif()\n"
            "kit_loop()\n"
            "unset(GONE)\nadd_test(NAME expands COMMAND p ${GONE} ${ALSO_GONE})\n"
            "set(ALSO_GONE)\n"
        ),
    }

    def test_a_helper_another_file_defines_runs_where_it_is_called(self):
        es = {e.name: e for e in ct.tree(self.FILES)}
        self.assertEqual(sorted(es), ["expands", "kept", "kit_cpu", "kit_gpu", "macro"])
        self.assertEqual(es["expands"].command, ["p", "${ALSO_GONE}"])
        cpu, gpu = es["kit_cpu"], es["kit_gpu"]
        self.assertEqual(
            (cpu.path, cpu.line, cpu.command, cpu.properties),
            (
                "k/tests/CMakeLists.txt",
                2,
                ["${KIT_PY}", "test_a.py", "test_b.py"],
                {"TIMEOUT": "${KIT_TIMEOUT}"},
            ),
        )
        self.assertEqual(
            (gpu.line, gpu.properties, gpu.labels),
            (5, {"LABELS": "gpu", "RESOURCE_LOCK": "${KIT_GPU_LOCK}"}, ["gpu"]),
        )

    def test_definitions_are_found_in_every_file(self):
        d = ct.definitions(self.FILES)
        self.assertEqual(sorted(d), ["kit_flag", "kit_loop", "kit_test"])
        self.assertEqual(
            (d["kit_test"].kind, d["kit_test"].params), ("function", ("name",))
        )
        self.assertEqual(d["kit_flag"].kind, "macro")


class TestGenerated(unittest.TestCase):
    def test_text_written_as_cmake_is_read_again_at_its_writers_line(self):
        es = entries(
            'set(_OUT "")\n'
            "foreach(f test_a.py test_b.py)\n"
            '  string(APPEND _OUT "add_test(inst_${f} \\"${KIT_PY}\\" \\"${f}\\")\\n")\n'
            "endforeach()\n"
            "if(WIN32)\n"
            '  string(APPEND _OUT "add_test(inst_win \\"${KIT_PY}\\")\\n")\n'
            "endif()\n"
            "add_test(NAME direct COMMAND p)\n"
        )
        self.assertEqual(
            sorted(es), ["direct", "inst_test_a.py", "inst_test_b.py", "inst_win"]
        )
        a, win = es["inst_test_a.py"], es["inst_win"]
        self.assertEqual(
            (a.generated, a.line, a.command, a.conditions),
            (True, 3, ["${KIT_PY}", "test_a.py"], ()),
        )
        self.assertEqual((win.line, win.conditions), (6, ("WIN32",)))
        self.assertFalse(es["direct"].generated)

    def test_a_text_appended_into_another_variable_is_one_test(self):
        got = ct.read(
            'set(_PAIR "")\n'
            "if(WIN32)\n"
            '  string(APPEND _PAIR "add_test(inst_pair \\"${KIT_PY}\\" pair.py)\\n")\n'
            "endif()\n"
            'string(APPEND _OUT "add_test(inst_a \\"${KIT_PY}\\" test_a.py)\\n${_PAIR}")\n',
            "k/CMakeLists.txt",
        ).entries
        self.assertEqual(
            [(e.name, e.line, e.conditions) for e in got],
            [("inst_pair", 3, ("WIN32",)), ("inst_a", 5, ())],
        )


class TestProperties(unittest.TestCase):
    def test_properties_another_file_sets_and_set_property(self):
        files = {
            "k/a/CMakeLists.txt": (
                "add_test(NAME one COMMAND p)\nset_property(TEST one APPEND PROPERTY LABELS quick)\n"
            ),
            "k/b/CMakeLists.txt": 'set_tests_properties(one PROPERTIES TIMEOUT 30 LABELS "x;y")\n',
        }
        (e,) = ct.tree(files)
        self.assertEqual(e.properties, {"LABELS": "quick", "TIMEOUT": "30"})
        self.assertEqual(
            ct.read(files["k/b/CMakeLists.txt"], "k/b/CMakeLists.txt").foreign,
            {"one": [{"TIMEOUT": "30", "LABELS": "x;y"}]},
        )


class TestInstall(unittest.TestCase):
    TEXT = (
        "set(D extra)\n"
        "install(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/ ${D} ${KIT_ROOT}/more DESTINATION share/kit\n"
        '  PATTERN "__pycache__" EXCLUDE PATTERN "test_gpu_*.py" EXCLUDE REGEX "/slow/" EXCLUDE)\n'
        'install(DIRECTORY data/ DESTINATION share/kit/data FILES_MATCHING PATTERN "*.json")\n'
        "install(FILES test_a.py ${D}/test_b.py DESTINATION share/kit)\n"
        "install(PROGRAMS ${CMAKE_CURRENT_SOURCE_DIR}/run_c.py ${KIT_ROOT}/test_d.py DESTINATION bin)\n"
        "install(FILES test_e.py DESTINATION share/kit RENAME test_f.py)\n"
    )

    def test_directory_rules_their_folders_and_what_they_leave_out(self):
        got = ct.read(self.TEXT, "k/tests/CMakeLists.txt").installs
        self.assertEqual(
            [(i.line, i.dirs, i.excluded, i.excluded_rx, i.only) for i in got[:2]],
            [
                (
                    2,
                    ("k/tests", "k/tests/extra", "${KIT_ROOT}/more"),
                    ("__pycache__", "test_gpu_*.py"),
                    ("/slow/",),
                    (),
                ),
                (4, ("k/tests/data",), (), (), ("*.json",)),
            ],
        )
        rule, data = got[:2]
        self.assertTrue(rule.copies("test_a.py"))
        self.assertFalse(rule.copies("test_gpu_b.py"))
        self.assertFalse(rule.copies("__pycache__/test_a.py"))
        self.assertTrue(rule.copies("slow/test_c.py"))
        self.assertFalse(rule.copies("slow/test_c.py", "/k/tests/slow/test_c.py"))
        self.assertTrue(data.copies("sub/a.json"))
        self.assertFalse(data.copies("a.txt"))

    def test_files_and_programs_rules_the_files_they_copy_under_their_names(self):
        got = ct.read(self.TEXT, "k/tests/CMakeLists.txt").installs
        self.assertEqual(
            [(i.line, i.dirs, i.files) for i in got[2:]],
            [
                (5, (), ("k/tests/test_a.py", "k/tests/extra/test_b.py")),
                (6, (), ("k/tests/run_c.py", "${KIT_ROOT}/test_d.py")),
                (7, (), ()),  # renamed: no file under its own name
            ],
        )

    def test_scan_gathers_every_files_rules(self):
        got = ct.scan(
            {
                "k/a/CMakeLists.txt": self.TEXT,
                "k/b/CMakeLists.txt": "add_test(NAME t COMMAND p)\n",
            }
        )
        self.assertEqual([e.name for e in got.entries], ["t"])
        self.assertEqual(
            [(i.path, (i.dirs + i.files)[:1]) for i in got.installs],
            [
                ("k/a/CMakeLists.txt", ("k/a",)),
                ("k/a/CMakeLists.txt", ("k/a/data",)),
                ("k/a/CMakeLists.txt", ("k/a/test_a.py",)),
                ("k/a/CMakeLists.txt", ("k/a/run_c.py",)),
                ("k/a/CMakeLists.txt", ()),
            ],
        )


if __name__ == "__main__":
    unittest.main()

# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""rkmon_lib/source_text.py: reading made-up sources of each kind without running them."""

import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from rkmon_lib import ci_scope, pr_lines  # noqa: E402
from rkmon_lib import source_text as st  # noqa: E402

PY = '''"""A module docstring
over two lines."""

import os  # a trailing comment


def outer(a,
          b):
    """One line."""
    text = "a # in a string is no comment"

    def inner():
        return 1

    return inner


class Box:
    def size(self):
        return 2
'''

CXX = """// leading comment
#include <vector>

/* a block
   comment */
template <typename T>
static inline int scale(const T& x, int k) {
  const char* s = "} not a close";
  if (k > 0) { return x * k; }
  return 0;
}

namespace kit {
void Runner::step(std::vector<int>& v) const {
  for (int i = 0; i < 3; ++i) {
    v.push_back(i);  // trailing
  }
}
}  // namespace kit
"""


class TestText(unittest.TestCase):
    def test_norm_and_literals(self):
        self.assertEqual(
            st.norm("Tile-Width: 4, must DIVIDE!"), "tile width 4 must divide"
        )
        self.assertEqual(
            st.literals('raise ValueError(f"bad {x} value" + \'two\') # "c"'),
            ["bad {x} value", "two", "c"],
        )

    def test_kind(self):
        for path, kind in (
            ("a/b.py", "py"),
            ("a/b.hpp", "cxx"),
            ("a/k.hip", "cxx"),
            ("a/CMakeLists.txt", "hash"),
            ("a/run.sh", "hash"),
            ("a/notes.md", "prose"),
            ("a/notes.txt", "prose"),
            ("a/blob.bin", ""),
        ):
            with self.subTest(path=path):
                self.assertEqual(st.kind(path), kind)

    def test_c_and_cpp_files_have_one_list_of_extensions(self):
        """pr_lines.CXX_EXT: the tree checks, the CI scope and the line rules read one list."""
        self.assertIs(st.CXX, pr_lines.CXX)
        self.assertIs(ci_scope.CXX, pr_lines.CXX)
        self.assertEqual(ci_scope.CODE_EXT, (*pr_lines.CXX_EXT, "py"))
        for name in ("a/b.inc", "a/b.inl", "a/b.cuh", "a/b.cu", "a/b.hxx"):
            with self.subTest(name=name):
                self.assertEqual(st.kind(name), "cxx")
                self.assertTrue(pr_lines.CODE.search(name))

    def test_json_leaves(self):
        self.assertEqual(
            st.leaves('{"a": {"b": [1, 2]}, "c": null}'),
            {"a/b/0": 1, "a/b/1": 2, "c": None},
        )
        self.assertEqual(st.leaves("not json"), {})
        self.assertEqual(st.leaves(None), {})


class TestProse(unittest.TestCase):
    def test_python_docstrings_and_comments(self):
        self.assertEqual(st.prose_lines("m.py", PY), {1, 2, 4, 9})

    def test_python_text_that_is_no_docstring_is_code(self):
        text = (
            "def make():\n"
            '    src = """\n'
            "# a made-up comment\n"
            "def test_x():\n"
            "    pass\n"
            '"""  # a real comment\n'
            "    return run(\n"
            '        r"""also code"""\n'
            "    )\n"
            "class Box:\n"
            "    r'''A docstring\n"
            "    over two lines.'''\n"
        )
        self.assertEqual(st.prose_lines("m.py", text), {6, 11, 12})

    def test_cxx_block_and_line_comments(self):
        self.assertEqual(st.prose_lines("m.cpp", CXX), {1, 4, 5, 16, 19})

    def test_hash_comments_and_documents(self):
        text = 'set(X "a#b")\n# a comment\nrun() # trailing\n'
        self.assertEqual(st.prose_lines("CMakeLists.txt", text), {2, 3})
        self.assertEqual(st.prose_lines("r.md", "one\ntwo"), {1, 2})
        self.assertEqual(st.prose_lines("x.bin", "# no"), set())


class TestSpans(unittest.TestCase):
    def test_brackets_strings_and_comments_by_language(self):
        for path, text, want in (
            (
                "m.py",
                'run(["a", "b,c"], k=f(1))  # (note\n',
                ([(3, 24), (4, 15), (21, 23)], [(5, 8), (10, 15)], [(27, 34)]),
            ),
            (
                "m.py",
                'x = """a (\nb""" + "c\nd = [1\n',
                ([(25, 28)], [(4, 15), (18, 20)], []),
            ),
            (
                "CMakeLists.txt",
                'set(X "a#b") # c(\necho a#b\n',
                ([(3, 11)], [(6, 11)], [(13, 17)]),
            ),
            (
                "m.cpp",
                'f(a, "x)") // g(\n/* h( */ k[1];',
                ([(1, 9), (27, 29)], [(5, 9)], [(11, 16), (17, 25)]),
            ),
        ):
            with self.subTest(path=path, text=text):
                self.assertEqual(st.code_spans(path, text), want)

    def test_lines_as_code(self):
        lines = st.code_lines("m.py", PY)
        self.assertEqual(
            [lines[i - 1] for i in (1, 2, 4, 9, 10)],
            ["", "", "import os  ", "", '    text = "a # in a string is no comment"'],
        )
        lines = st.code_lines("m.cpp", CXX)
        self.assertEqual(
            [lines[i - 1] for i in (1, 4, 5, 16, 19)],
            ["", "", "", "    v.push_back(i);  ", "}  "],
        )
        for path, text, want in (
            ("m.cpp", "int a; /* x\ny */ int b;\n", ["int a; ", " int b;", ""]),
            ("CMakeLists.txt", "# c\nrun(a#b) # d", ["", "run(a#b) "]),
            ("r.md", "one\ntwo", ["", ""]),
            ("x.json", '{\n  "a": 1\n}', ["{", '  "a": 1', "}"]),
        ):
            with self.subTest(path=path):
                self.assertEqual(st.code_lines(path, text), want)

    def test_the_elements_of_a_bracket(self):
        text = 'f(a, [b, c], "d,e", """g,\nh""", )'
        self.assertEqual(
            st.elements(text, 2, len(text) - 1), [(2, 3), (4, 11), (12, 18), (19, 30)]
        )


class TestFunctions(unittest.TestCase):
    def test_python_by_indentation(self):
        self.assertEqual(
            st.functions("m.py", PY),
            [("outer", 7, 15), ("inner", 12, 13), ("Box", 18, 20), ("size", 19, 20)],
        )

    def test_cxx_by_braces(self):
        self.assertEqual(
            st.functions("m.cpp", CXX), [("scale", 6, 11), ("step", 14, 18)]
        )


if __name__ == "__main__":
    unittest.main()

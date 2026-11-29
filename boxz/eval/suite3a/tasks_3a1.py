"""Phase 3A.1 tasks: functional execution and connected composition.

Every task here has a new ``x31_`` id.  The 454 tasks in :mod:`tasks` are not
touched -- this module *adds* to the corpus, because a benchmark whose
questions change underneath a historical score cannot be compared to itself.

What is different about these tasks
-----------------------------------
Phase 3A asked "does the required construct appear?".  These ask "does the code
do the thing?".  A task that prints a value is graded by running it and reading
stdout; a task that wires a button to an output element is graded by loading the
page, clicking the button, and reading the DOM back.

That distinction is not cosmetic.  The dead-page example in
``tests/test_eval_suite_3a1.py`` contains every required construct and fails,
because the click does nothing.

Availability
------------
A behavioural grader that cannot run reports ``unavailable`` and is excluded
from the denominator.  It never passes and it never fails.  The suite remains
runnable on a machine with no Node and no jsdom; it just measures fewer things.
"""

from __future__ import annotations

from typing import Dict, List

from .tasks import _any, _code, _has, _no, _t

__all__ = ["TASKS_3A1", "COMPOSITION_IDS"]

TASKS_3A1: List[Dict] = []


def _py(expect: str, stdin: str = "", mode: str = "contains",
        max_new_tokens: int = 200) -> List[Dict]:
    return [{"kind": "code_block", "language": "python"},
            {"kind": "python_behavior", "language": "python",
             "expect": expect, "stdin": stdin, "mode": mode}]


def _js(expect: str, stdin: str = "", mode: str = "contains",
        max_new_tokens: int = 200) -> List[Dict]:
    return [{"kind": "code_block", "language": "javascript"},
            {"kind": "js_behavior", "language": "javascript",
             "expect": expect, "stdin": stdin, "mode": mode}]


# ===========================================================================
# 1. Python: the program must produce the right stdout
# ===========================================================================
TASKS_3A1 += [
    _t("x31_py_arith", "python", "Write a Python program that prints 17 * 23.",
       _py("391"), max_new_tokens=120),
    _t("x31_py_multiline", "python",
       "Write a Python program that prints the numbers 1, 2 and 3 on three "
       "separate lines.", _py("1 2 3"), max_new_tokens=140),
    _t("x31_py_input_double", "python",
       "Write a Python program that reads a number and prints it doubled.",
       _py("28", stdin="14\n"), max_new_tokens=160),
    _t("x31_py_sum_range", "python",
       "Write a Python program that prints the sum of the numbers 1 to 10.",
       _py("55"), max_new_tokens=140),
    _t("x31_py_reverse_string", "python",
       "Write a Python program that prints 'hello' reversed.",
       _py("olleh"), max_new_tokens=140),
    _t("x31_py_fizzbuzz3", "python",
       "Write a Python program that prints 'Fizz' for multiples of 3 from 1 to "
       "3, including the number otherwise.",
       _py("1\n2\nFizz"), max_new_tokens=200),
    _t("x31_py_dict_lookup", "python",
       "Write a Python program with a dict {'a': 1, 'b': 2} that prints the "
       "value for key 'b'.", _py("2"), max_new_tokens=160),
    _t("x31_py_factorial", "python",
       "Write a Python function that returns the factorial of n, and print "
       "factorial(5).", _py("120"), max_new_tokens=200),
    _t("x31_py_count_words", "python",
       "Write a Python program that counts the words in 'the cat sat' and "
       "prints the count.", _py("3"), max_new_tokens=180),
    _t("x31_py_evens", "python",
       "Write a Python list comprehension that collects even numbers from 1 to "
       "6, then print the list.", _py("2, 4, 6"), max_new_tokens=180),
    _t("x31_py_try_divide", "python",
       "Write a Python program that divides 10 by 2 inside a try block and "
       "prints the result.", _py("5"), max_new_tokens=180),
    _t("x31_py_caught_exception", "python",
       "Write a Python program that raises a ValueError inside try, catches "
       "it, and prints 'caught'.", _py("caught"), max_new_tokens=200),
    _t("x31_py_sort_list", "python",
       "Write a Python program that sorts [3, 1, 2] and prints the result.",
       _py("1, 2, 3"), max_new_tokens=160),
    _t("x31_py_max_of_list", "python",
       "Write a Python program that prints the largest number in [4, 9, 2].",
       _py("9"), max_new_tokens=160),
    _t("x31_py_fstring_greet", "python",
       "Write a Python program that prints 'Hello, Ann' using an f-string with "
       "the name in a variable.", _py("Hello, Ann"), max_new_tokens=180),
    _t("x31_py_class_method", "python",
       "Write a Python class with a method that returns 42, and print the "
       "result of calling it.", _py("42"), max_new_tokens=220),
    _t("x31_py_while_countdown", "python",
       "Write a Python while loop that prints 3, 2, 1 then 'go'.",
       _py("3 2 1 go"), max_new_tokens=200),
    _t("x31_py_string_split_count", "python",
       "Write a Python program that splits 'a,b,c' on commas and prints how "
       "many pieces there are.", _py("3"), max_new_tokens=180),
]

# ===========================================================================
# 2. JavaScript: Node must produce the right stdout
# ===========================================================================
TASKS_3A1 += [
    _t("x31_js_arithmetic", "javascript",
       "Write a JavaScript program that prints 17 * 23.",
       _js("391"), max_new_tokens=120),
    _t("x31_js_map_double", "javascript",
       "Write JavaScript that doubles each number in [1, 2, 3] with map and "
       "prints the result.", _js("2,4,6"), max_new_tokens=180),
    _t("x31_js_filter_odds", "javascript",
       "Write JavaScript that filters the odd numbers from [1, 2, 3, 4] and "
       "prints them.", _js("1,3"), max_new_tokens=180),
    _t("x31_js_reduce_sum", "javascript",
       "Write JavaScript that sums [4, 5, 6] with reduce and prints the total.",
       _js("15"), max_new_tokens=180),
    _t("x31_js_string_upper", "javascript",
       "Write JavaScript that prints 'hello' in uppercase.",
       _js("HELLO"), max_new_tokens=140),
    _t("x31_js_template_literal", "javascript",
       "Write JavaScript that prints 'n=7' using a template literal with n "
       "set to 7.", _js("n=7"), max_new_tokens=160),
    _t("x31_js_json_roundtrip", "javascript",
       "Write JavaScript that stringifies an object with a=1 and prints the "
       "result.", _js('{"a":1}'), max_new_tokens=180),
    _t("x31_js_sort_numbers", "javascript",
       "Write JavaScript that sorts [10, 9, 100] numerically and prints the "
       "result.", _js("9,10,100"), max_new_tokens=200),
    _t("x31_js_destructure", "javascript",
       "Write JavaScript that destructures {a: 2, b: 3} and prints a * b.",
       _js("6"), max_new_tokens=180),
    _t("x31_js_spread_max", "javascript",
       "Write JavaScript that finds the largest value in [3, 8, 5] using "
       "Math.max and spread, and prints it.", _js("8"), max_new_tokens=180),
    _t("x31_js_async_await", "javascript",
       "Write an async JavaScript function that awaits a promise resolving to "
       "5 and prints the value.", _js("5"), max_new_tokens=220),
    _t("x31_js_closure_counter", "javascript",
       "Write JavaScript with a closure counter function that you call twice, "
       "printing both values.", _js("1 2"), max_new_tokens=220),
    _t("x31_js_class_method", "javascript",
       "Write a JavaScript class with a method returning 42 and print the "
       "result of calling it.", _js("42"), max_new_tokens=220),
    _t("x31_js_try_catch_log", "javascript",
       "Write JavaScript that throws inside try, catches the error, and prints "
       "'handled'.", _js("handled"), max_new_tokens=200),
    _t("x31_js_recursion_factorial", "javascript",
       "Write a recursive JavaScript factorial function and print factorial(4).",
       _js("24"), max_new_tokens=220),
    _t("x31_js_object_keys", "javascript",
       "Write JavaScript that prints the keys of {a: 1, b: 2} sorted.",
       _js("a,b"), max_new_tokens=180),
]

# ===========================================================================
# 3. HTML/CSS: the browser-computed style must be right
# ===========================================================================
TASKS_3A1 += [
    _t("x31_css_color_red", "html_css",
       "Write CSS that makes every element with class 'box' red.",
       [{"kind": "code_block", "language": "css"},
        {"kind": "css_computed", "selector": ".box", "props": {"color": "red"}}],
       max_new_tokens=140),
    _t("x31_css_background_blue", "html_css",
       "Write CSS that gives the class 'panel' a blue background.",
       [{"kind": "code_block", "language": "css"},
        {"kind": "css_computed", "selector": ".panel",
         "props": {"background-color": "blue"}}], max_new_tokens=160),
    _t("x31_css_font_size", "html_css",
       "Write CSS that sets the font size of '.note' to 20px.",
       [{"kind": "code_block", "language": "css"},
        {"kind": "css_computed", "selector": ".note", "props": {"font-size": "20px"}}],
       max_new_tokens=140),
    _t("x31_css_padding", "html_css",
       "Write CSS that adds 12px of padding to '.card'.",
       [{"kind": "code_block", "language": "css"},
        {"kind": "css_computed", "selector": ".card", "props": {"padding-top": "12px"}}],
       max_new_tokens=140),
    _t("x31_css_hidden", "html_css",
       "Write CSS that hides '.gone' using display.",
       [{"kind": "code_block", "language": "css"},
        {"kind": "css_computed", "selector": ".gone", "props": {"display": "none"}}],
       max_new_tokens=140),
    _t("x31_css_text_centre", "html_css",
       "Write CSS that centres the text of 'h1'.",
       [{"kind": "code_block", "language": "css"},
        {"kind": "css_computed", "selector": "h1", "props": {"text-align": "center"}}],
       max_new_tokens=140),
    _t("x31_css_opacity", "html_css",
       "Write CSS that makes '.faded' half transparent with opacity.",
       [{"kind": "code_block", "language": "css"},
        {"kind": "css_computed", "selector": ".faded", "props": {"opacity": "0.5"}}],
       max_new_tokens=140),
    _t("x31_css_position", "html_css",
       "Write CSS that positions '.pin' absolutely.",
       [{"kind": "code_block", "language": "css"},
        {"kind": "css_computed", "selector": ".pin",
         "props": {"position": "absolute"}}], max_new_tokens=140),
    _t("x31_css_flex", "html_css",
       "Write CSS that makes '.row' a flex container.",
       [{"kind": "code_block", "language": "css"},
        {"kind": "css_computed", "selector": ".row", "props": {"display": "flex"}}],
       max_new_tokens=140),
    _t("x31_css_border", "html_css",
       "Write CSS that gives '.framed' a 2px solid border.",
       [{"kind": "code_block", "language": "css"},
        {"kind": "css_computed", "selector": ".framed",
         "props": {"border-top-width": "2px", "border-top-style": "solid"}}],
       max_new_tokens=160),
    _t("x31_css_id_selector", "html_css",
       "Write CSS that colours the element with id 'main' green.",
       [{"kind": "code_block", "language": "css"},
        {"kind": "css_computed", "selector": "#main", "html": '<div id="main">x</div>',
         "props": {"color": "green"}}], max_new_tokens=140),
]

# ===========================================================================
# 4. Composition: separate features must work together
# ===========================================================================
_HTML_BUTTON = '<button id="btn">go</button><p id="out">start</p>'

TASKS_3A1 += [
    _t("x31_comp_counter", "composition",
       "Build a page with a button that adds one to a counter shown in a "
       "paragraph. Clicking once must show 1.",
       [{"kind": "dom_behavior", "html": _HTML_BUTTON, "language": "html",
         "actions": [{"click": "#btn"}],
         "read": {"text": {"out": "#out"}}, "expect": {"out": "1"}}],
       max_new_tokens=260, composition=True),
    _t("x31_comp_counter_three", "composition",
       "Build a page whose button increments a displayed counter. After three "
       "clicks the counter must read 3.",
       [{"kind": "dom_behavior", "html": _HTML_BUTTON, "language": "html",
         "actions": [{"click": "#btn"}, {"click": "#btn"}, {"click": "#btn"}],
         "read": {"text": {"out": "#out"}}, "expect": {"out": "3"}}],
       max_new_tokens=260, composition=True),
    _t("x31_comp_toggle_text", "composition",
       "Build a page where clicking a button changes a paragraph from 'off' to "
       "'on'.",
       [{"kind": "dom_behavior", "language": "html",
         "html": '<button id="btn">x</button><p id="out">off</p>',
         "actions": [{"click": "#btn"}],
         "read": {"text": {"out": "#out"}}, "expect": {"out": "on"}}],
       max_new_tokens=260, composition=True),
    _t("x31_comp_toggle_twice", "composition",
       "Build a page where a button toggles a paragraph between 'on' and "
       "'off'. One click must show 'on'; a second must return it to 'off'.",
       [{"kind": "dom_behavior", "language": "html",
         "html": '<button id="btn">x</button><p id="out">off</p>',
         "actions": [{"click": "#btn"}, {"click": "#btn"}],
         "read": {"text": {"out": "#out"}}, "expect": {"out": "off"}}],
       max_new_tokens=300, composition=True),
    _t("x31_comp_add_to_list", "composition",
       "Build a page with a button that appends a new list item each time it "
       "is clicked. Two clicks must produce two items.",
       [{"kind": "dom_behavior", "language": "html",
         "html": '<button id="btn">add</button><ul id="list"></ul>',
         "actions": [{"click": "#btn"}, {"click": "#btn"}],
         "read": {"count": {"items": "#list li"}}, "expect": {"items": "2"}}],
       max_new_tokens=300, composition=True),
    _t("x31_comp_input_echo", "composition",
       "Build a page with a text input and a button that copies the input "
       "value into a paragraph with id 'out'.",
       [{"kind": "dom_behavior", "language": "html",
         "html": '<input id="field"><button id="btn">go</button><p id="out"></p>',
         "actions": [{"set": {"selector": "#field", "value": "hello"}},
                     {"click": "#btn"}],
         "read": {"text": {"out": "#out"}}, "expect": {"out": "hello"}}],
       max_new_tokens=300, composition=True),
    _t("x31_comp_sum_two_inputs", "composition",
       "Build a page with two number inputs and a button that shows their sum "
       "in a paragraph with id 'out'.",
       [{"kind": "dom_behavior", "language": "html",
         "html": ('<input id="a" type="number"><input id="b" type="number">'
                  '<button id="btn">add</button><p id="out"></p>'),
         "actions": [{"set": {"selector": "#a", "value": "4"}},
                     {"set": {"selector": "#b", "value": "9"}},
                     {"click": "#btn"}],
         "read": {"text": {"out": "#out"}}, "expect": {"out": "13"}}],
       max_new_tokens=320, composition=True),
    _t("x31_comp_tab_switch", "composition",
       "Build two tabs. Clicking the second tab must show its panel by setting "
       "the paragraph with id 'out' to 'two'.",
       [{"kind": "dom_behavior", "language": "html",
         "html": ('<button id="t1">one</button><button id="t2">two</button>'
                  '<p id="out">one</p>'),
         "actions": [{"click": "#t2"}],
         "read": {"text": {"out": "#out"}}, "expect": {"out": "two"}}],
       max_new_tokens=300, composition=True),
    _t("x31_comp_modal_open", "composition",
       "Build a page with a hidden modal. Clicking the open button must set the "
       "modal's display to block.",
       [{"kind": "dom_behavior", "language": "html",
         "html": ('<button id="open">open</button>'
                  '<div id="modal" style="display:none">hi</div>'),
         "actions": [{"click": "#open"}],
         "read": {"style": {"m": {"selector": "#modal", "props": ["display"]}}},
         "expect": {}}],
       max_new_tokens=300, composition=True),
    _t("x31_comp_form_error", "composition",
       "Build a form with an input and a button. Clicking the button with an "
       "empty input must put an error message in the paragraph with id 'out'.",
       [{"kind": "dom_behavior", "language": "html",
         "html": ('<input id="name"><button id="btn">send</button>'
                  '<p id="out"></p>'),
         "actions": [{"click": "#btn"}],
         "read": {"text": {"out": "#out"}}, "expect": {"out": "required"}}],
       max_new_tokens=320, composition=True),
    _t("x31_comp_class_toggle", "composition",
       "Build a page where a button toggles the class 'active' on a div with "
       "id 'box'.",
       [{"kind": "dom_behavior", "language": "html",
         "html": '<button id="btn">x</button><div id="box"></div>',
         "actions": [{"click": "#btn"}],
         "read": {"exists": {"active": "#box.active"}},
         "expect": {"active": True}}],
       max_new_tokens=280, composition=True),
    _t("x31_comp_clear_list", "composition",
       "Build a page with a list of three items and a button that empties the "
       "list.",
       [{"kind": "dom_behavior", "language": "html",
         "html": ('<button id="btn">clear</button>'
                  '<ul id="list"><li>a</li><li>b</li><li>c</li></ul>'),
         "actions": [{"click": "#btn"}],
         "read": {"count": {"items": "#list li"}}, "expect": {"items": "0"}}],
       max_new_tokens=280, composition=True),
    _t("x31_comp_disable_after_click", "composition",
       "Build a page with a button that disables itself after being clicked.",
       [{"kind": "dom_behavior", "language": "html",
         "html": '<button id="btn">once</button><p id="out"></p>',
         "actions": [{"click": "#btn"}],
         "read": {"exists": {"disabled": "#btn[disabled]"}},
         "expect": {"disabled": True}}],
       max_new_tokens=280, composition=True),
    _t("x31_comp_two_counters", "composition",
       "Build a page with two independent buttons, each incrementing its own "
       "displayed counter. Clicking the first twice must show 2 and the "
       "second stays 0.",
       [{"kind": "dom_behavior", "language": "html",
         "html": ('<button id="a">A</button><p id="na">0</p>'
                  '<button id="b">B</button><p id="nb">0</p>'),
         "actions": [{"click": "#a"}, {"click": "#a"}],
         "read": {"text": {"na": "#na", "nb": "#nb"}},
         "expect": {"na": "2", "nb": "0"}}],
       max_new_tokens=340, composition=True),
    _t("x31_comp_calculator_add", "composition",
       "Build a calculator with two number inputs and a button that displays "
       "the product of the two numbers in a paragraph with id 'out'.",
       [{"kind": "dom_behavior", "language": "html",
         "html": ('<input id="a" type="number"><input id="b" type="number">'
                  '<button id="btn">*</button><p id="out"></p>'),
         "actions": [{"set": {"selector": "#a", "value": "6"}},
                     {"set": {"selector": "#b", "value": "7"}},
                     {"click": "#btn"}],
         "read": {"text": {"out": "#out"}}, "expect": {"out": "42"}}],
       max_new_tokens=340, composition=True),
]

#: Tasks whose graders check that several features work *together*.
COMPOSITION_IDS = [t["id"] for t in TASKS_3A1 if t.get("composition")]

__all__ += ["COMPOSITION_IDS"]

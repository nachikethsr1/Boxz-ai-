"""Hand-written correct answers for every Phase 3A.1 task.

These exist to prove the new task set is *passable*: if a task cannot be
satisfied by good code, a zero from a model says nothing about the model.

They are deliberately plain.  A model that writes better code than this still
passes; a model that writes plausible-looking code that does nothing does not.
"""

GOLDEN = {
    # ---- python -----------------------------------------------------------
    "x31_py_arith": "```python\nprint(17 * 23)\n```",
    "x31_py_multiline": "```python\nprint(1)\nprint(2)\nprint(3)\n```",
    "x31_py_input_double": "```python\nn = int(input())\nprint(n * 2)\n```",
    "x31_py_sum_range": "```python\nprint(sum(range(1, 11)))\n```",
    "x31_py_reverse_string": "```python\nprint('hello'[::-1])\n```",
    "x31_py_fizzbuzz3": (
        "```python\nfor i in range(1, 4):\n"
        "    print('Fizz' if i % 3 == 0 else i)\n```"),
    "x31_py_dict_lookup": "```python\nd = {'a': 1, 'b': 2}\nprint(d['b'])\n```",
    "x31_py_factorial": (
        "```python\ndef factorial(n):\n    r = 1\n"
        "    for i in range(1, n + 1):\n        r *= i\n    return r\n\n"
        "print(factorial(5))\n```"),
    "x31_py_count_words": "```python\nprint(len('the cat sat'.split()))\n```",
    "x31_py_evens": "```python\nprint([n for n in range(1, 7) if n % 2 == 0])\n```",
    "x31_py_try_divide": "```python\ntry:\n    print(10 / 2)\nexcept ZeroDivisionError:\n    print('no')\n```",
    "x31_py_caught_exception": (
        "```python\ntry:\n    raise ValueError('x')\n"
        "except ValueError:\n    print('caught')\n```"),
    "x31_py_sort_list": "```python\nprint(sorted([3, 1, 2]))\n```",
    "x31_py_max_of_list": "```python\nprint(max([4, 9, 2]))\n```",
    "x31_py_fstring_greet": "```python\nname = 'Ann'\nprint(f'Hello, {name}')\n```",
    "x31_py_class_method": (
        "```python\nclass Thing:\n    def answer(self):\n        return 42\n\n"
        "print(Thing().answer())\n```"),
    "x31_py_while_countdown": (
        "```python\nn = 3\nwhile n > 0:\n    print(n)\n    n -= 1\nprint('go')\n```"),
    "x31_py_string_split_count": "```python\nprint(len('a,b,c'.split(',')))\n```",

    # ---- javascript -------------------------------------------------------
    "x31_js_arithmetic": "```javascript\nconsole.log(17 * 23);\n```",
    "x31_js_map_double": (
        "```javascript\nconsole.log([1,2,3].map(n => n * 2).join(','));\n```"),
    "x31_js_filter_odds": (
        "```javascript\nconsole.log([1,2,3,4].filter(n => n % 2).join(','));\n```"),
    "x31_js_reduce_sum": (
        "```javascript\nconsole.log([4,5,6].reduce((a, b) => a + b, 0));\n```"),
    "x31_js_string_upper": (
        "```javascript\nconsole.log('hello'.toUpperCase());\n```"),
    "x31_js_template_literal": (
        "```javascript\nconst n = 7;\nconsole.log(`n=${n}`);\n```"),
    "x31_js_json_roundtrip": (
        "```javascript\nconsole.log(JSON.stringify({a: 1}));\n```"),
    "x31_js_sort_numbers": (
        "```javascript\nconsole.log([10,9,100].sort((a, b) => a - b).join(','));\n```"),
    "x31_js_destructure": (
        "```javascript\nconst {a, b} = {a: 2, b: 3};\nconsole.log(a * b);\n```"),
    "x31_js_spread_max": (
        "```javascript\nconsole.log(Math.max(...[3, 8, 5]));\n```"),
    "x31_js_async_await": (
        "```javascript\nasync function go() {\n"
        "  const v = await Promise.resolve(5);\n  console.log(v);\n}\ngo();\n```"),
    "x31_js_closure_counter": (
        "```javascript\nfunction makeCounter() {\n  let n = 0;\n"
        "  return () => ++n;\n}\nconst c = makeCounter();\n"
        "console.log(c());\nconsole.log(c());\n```"),
    "x31_js_class_method": (
        "```javascript\nclass Thing {\n  answer() { return 42; }\n}\n"
        "console.log(new Thing().answer());\n```"),
    "x31_js_try_catch_log": (
        "```javascript\ntry {\n  throw new Error('x');\n"
        "} catch (e) {\n  console.log('handled');\n}\n```"),
    "x31_js_recursion_factorial": (
        "```javascript\nfunction fact(n) {\n  return n <= 1 ? 1 : n * fact(n - 1);\n}\n"
        "console.log(fact(4));\n```"),
    "x31_js_object_keys": (
        "```javascript\nconsole.log(Object.keys({a: 1, b: 2}).sort().join(','));\n```"),

    # ---- html / css -------------------------------------------------------
    "x31_css_color_red": "```css\n.box { color: red; }\n```",
    "x31_css_background_blue": "```css\n.panel { background-color: blue; }\n```",
    "x31_css_font_size": "```css\n.note { font-size: 20px; }\n```",
    "x31_css_padding": "```css\n.card { padding: 12px; }\n```",
    "x31_css_hidden": "```css\n.gone { display: none; }\n```",
    "x31_css_text_centre": "```css\nh1 { text-align: center; }\n```",
    "x31_css_opacity": "```css\n.faded { opacity: 0.5; }\n```",
    "x31_css_position": "```css\n.pin { position: absolute; }\n```",
    "x31_css_flex": "```css\n.row { display: flex; }\n```",
    "x31_css_border": "```css\n.framed { border: 2px solid black; }\n```",
    "x31_css_id_selector": "```css\n#main { color: green; }\n```",

    # ---- composition ------------------------------------------------------
    "x31_comp_counter": (
        "```html\n<script>\nlet n = 0;\n"
        "document.getElementById('btn').addEventListener('click', () => {\n"
        "  n += 1;\n  document.getElementById('out').textContent = String(n);\n"
        "});\n</script>\n```"),
    "x31_comp_counter_three": (
        "```html\n<script>\nlet n = 0;\n"
        "document.getElementById('btn').onclick = () => {\n"
        "  n++; document.getElementById('out').textContent = n;\n};\n</script>\n```"),
    "x31_comp_toggle_text": (
        "```html\n<script>\n"
        "document.getElementById('btn').addEventListener('click', () => {\n"
        "  document.getElementById('out').textContent = 'on';\n});\n</script>\n```"),
    "x31_comp_toggle_twice": (
        "```html\n<script>\nlet on = false;\n"
        "document.getElementById('btn').addEventListener('click', () => {\n"
        "  on = !on;\n  document.getElementById('out').textContent = on ? 'on' : 'off';\n"
        "});\n</script>\n```"),
    "x31_comp_add_to_list": (
        "```html\n<script>\n"
        "document.getElementById('btn').addEventListener('click', () => {\n"
        "  const li = document.createElement('li');\n"
        "  li.textContent = 'item';\n"
        "  document.getElementById('list').appendChild(li);\n});\n</script>\n```"),
    "x31_comp_input_echo": (
        "```html\n<script>\n"
        "document.getElementById('btn').addEventListener('click', () => {\n"
        "  document.getElementById('out').textContent =\n"
        "    document.getElementById('field').value;\n});\n</script>\n```"),
    "x31_comp_sum_two_inputs": (
        "```html\n<script>\n"
        "document.getElementById('btn').addEventListener('click', () => {\n"
        "  const a = Number(document.getElementById('a').value);\n"
        "  const b = Number(document.getElementById('b').value);\n"
        "  document.getElementById('out').textContent = String(a + b);\n"
        "});\n</script>\n```"),
    "x31_comp_tab_switch": (
        "```html\n<script>\n"
        "document.getElementById('t2').addEventListener('click', () => {\n"
        "  document.getElementById('out').textContent = 'two';\n});\n</script>\n```"),
    "x31_comp_modal_open": (
        "```html\n<script>\n"
        "document.getElementById('open').addEventListener('click', () => {\n"
        "  document.getElementById('modal').style.display = 'block';\n"
        "});\n</script>\n```"),
    "x31_comp_form_error": (
        "```html\n<script>\n"
        "document.getElementById('btn').addEventListener('click', () => {\n"
        "  const v = document.getElementById('name').value;\n"
        "  document.getElementById('out').textContent = v ? 'ok' : 'required';\n"
        "});\n</script>\n```"),
    "x31_comp_class_toggle": (
        "```html\n<script>\n"
        "document.getElementById('btn').addEventListener('click', () => {\n"
        "  document.getElementById('box').classList.add('active');\n"
        "});\n</script>\n```"),
    "x31_comp_clear_list": (
        "```html\n<script>\n"
        "document.getElementById('btn').addEventListener('click', () => {\n"
        "  document.getElementById('list').innerHTML = '';\n});\n</script>\n```"),
    "x31_comp_disable_after_click": (
        "```html\n<script>\n"
        "document.getElementById('btn').addEventListener('click', (e) => {\n"
        "  e.currentTarget.disabled = true;\n"
        "  document.getElementById('out').textContent = 'done';\n});\n</script>\n```"),
    "x31_comp_two_counters": (
        "```html\n<script>\nlet a = 0, b = 0;\n"
        "document.getElementById('a').addEventListener('click', () => {\n"
        "  a++; document.getElementById('na').textContent = String(a);\n});\n"
        "document.getElementById('b').addEventListener('click', () => {\n"
        "  b++; document.getElementById('nb').textContent = String(b);\n});\n"
        "</script>\n```"),
    "x31_comp_calculator_add": (
        "```html\n<script>\n"
        "document.getElementById('btn').addEventListener('click', () => {\n"
        "  const a = Number(document.getElementById('a').value);\n"
        "  const b = Number(document.getElementById('b').value);\n"
        "  document.getElementById('out').textContent = String(a * b);\n"
        "});\n</script>\n```"),
}

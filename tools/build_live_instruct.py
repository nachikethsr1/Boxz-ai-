"""Build the instruction set the live demo is fine-tuned on.

Every example is either (a) project-authored seed text from the repo's own
``boxz_instruct_expanded.jsonl``, or (b) generated here from templates over the
model's actual pretraining domains (HTML/CSS/JS/Three.js).  Nothing is fetched
from another model.  Questions and answers are paraphrased in many surface
forms so the model learns *format and voice*, not a lookup table.
"""
import json
import random
from pathlib import Path

OUT = Path("data/sources/live_instruct.jsonl")
rng = random.Random(1234)

def ex(q, a):
    return {"messages": [{"role": "user", "content": q},
                         {"role": "assistant", "content": a}]}

rows = []

# ---- (a) project-authored seeds -------------------------------------------
seed = Path("data/sources/boxz_instruct_expanded.jsonl")
if seed.exists():
    for ln in seed.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            rows.append(json.loads(ln))

# ---- (b) templated code examples -----------------------------------------
HTML = [
    ("a red box centred on the page",
     "<!DOCTYPE html>\n<html>\n<head>\n<style>\n  body { display: flex; align-items: center; justify-content: center; height: 100vh; margin: 0; }\n  .box { width: 200px; height: 200px; background: #e74c3c; }\n</style>\n</head>\n<body>\n  <div class=\"box\"></div>\n</body>\n</html>"),
    ("a button that changes its text when clicked",
     "<!DOCTYPE html>\n<html>\n<body>\n  <button id=\"b\">Click me</button>\n  <script>\n    const b = document.getElementById('b');\n    b.addEventListener('click', () => { b.textContent = 'Clicked!'; });\n  </script>\n</body>\n</html>"),
    ("a simple page with a heading and a paragraph",
     "<!DOCTYPE html>\n<html>\n<head>\n  <title>My Page</title>\n</head>\n<body>\n  <h1>Hello, world</h1>\n  <p>This is a paragraph of text.</p>\n</body>\n</html>"),
    ("a grid of nine cells",
     "<!DOCTYPE html>\n<html>\n<head>\n<style>\n  .grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; }\n  .cell { background: #ddd; height: 60px; }\n</style>\n</head>\n<body>\n  <div class=\"grid\">\n    <div class=\"cell\"></div><div class=\"cell\"></div><div class=\"cell\"></div>\n    <div class=\"cell\"></div><div class=\"cell\"></div><div class=\"cell\"></div>\n    <div class=\"cell\"></div><div class=\"cell\"></div><div class=\"cell\"></div>\n  </div>\n</body>\n</html>"),
    ("a blue circle that spins",
     "<!DOCTYPE html>\n<html>\n<head>\n<style>\n  @keyframes spin { to { transform: rotate(360deg); } }\n  .circle { width: 100px; height: 100px; border-radius: 50%;\n            background: #3498db; animation: spin 2s linear infinite; }\n</style>\n</head>\n<body>\n  <div class=\"circle\"></div>\n</body>\n</html>"),
    ("an input field and a button that shows what you typed",
     "<!DOCTYPE html>\n<html>\n<body>\n  <input id=\"i\" placeholder=\"Type here\">\n  <button id=\"b\">Show</button>\n  <p id=\"o\"></p>\n  <script>\n    document.getElementById('b').addEventListener('click', () => {\n      document.getElementById('o').textContent = document.getElementById('i').value;\n    });\n  </script>\n</body>\n</html>"),
]
CSS = [
    ("make a div have a rounded border and a shadow",
     ".card {\n  border: 1px solid #ddd;\n  border-radius: 8px;\n  box-shadow: 0 2px 8px rgba(0, 0, 0, 0.15);\n  padding: 16px;\n}"),
    ("centre text horizontally and vertically in the viewport",
     "body {\n  display: flex;\n  align-items: center;\n  justify-content: center;\n  height: 100vh;\n  margin: 0;\n}"),
    ("three columns of equal width",
     ".row {\n  display: grid;\n  grid-template-columns: repeat(3, 1fr);\n  gap: 12px;\n}"),
    ("a dark theme background with light text",
     "body {\n  background: #1e1e1e;\n  color: #f0f0f0;\n}"),
    ("make an image fill its container without distorting",
     "img {\n  width: 100%;\n  height: 100%;\n  object-fit: cover;\n}"),
]
JS = [
    ("toggle a class on a button click",
     "const el = document.getElementById('box');\ndocument.getElementById('toggle').addEventListener('click', () => {\n  el.classList.toggle('active');\n});"),
    ("create an array of numbers and sum it",
     "const numbers = [1, 2, 3, 4, 5];\nconst total = numbers.reduce((sum, n) => sum + n, 0);\nconsole.log(total);"),
    ("fetch JSON from an API and log it",
     "async function load() {\n  const res = await fetch('/api/data');\n  const data = await res.json();\n  console.log(data);\n}\nload();"),
    ("write a function that reverses a string",
     "function reverse(s) {\n  return s.split('').reverse().join('');\n}"),
    ("loop from one to ten and print even numbers",
     "for (let i = 1; i <= 10; i++) {\n  if (i % 2 === 0) console.log(i);\n}"),
]
THREE = [
    ("a rotating cube with three.js",
     "import * as THREE from 'three';\n\nconst scene = new THREE.Scene();\nconst camera = new THREE.PerspectiveCamera(75, innerWidth / innerHeight, 0.1, 1000);\ncamera.position.z = 3;\n\nconst renderer = new THREE.WebGLRenderer({ antialias: true });\nrenderer.setSize(innerWidth, innerHeight);\ndocument.body.appendChild(renderer.domElement);\n\nconst cube = new THREE.Mesh(\n  new THREE.BoxGeometry(),\n  new THREE.MeshStandardMaterial({ color: 0x44aa88 })\n);\nscene.add(cube);\nscene.add(new THREE.AmbientLight(0xffffff, 0.8));\n\nfunction animate() {\n  requestAnimationFrame(animate);\n  cube.rotation.x += 0.01;\n  cube.rotation.y += 0.01;\n  renderer.render(scene, camera);\n}\nanimate();"),
    ("a green plane as a ground in three.js",
     "const ground = new THREE.Mesh(\n  new THREE.PlaneGeometry(20, 20),\n  new THREE.MeshStandardMaterial({ color: 0x2ecc71 })\n);\nground.rotation.x = -Math.PI / 2;\nscene.add(ground);"),
    ("respond to a window resize in three.js",
     "window.addEventListener('resize', () => {\n  camera.aspect = innerWidth / innerHeight;\n  camera.updateProjectionMatrix();\n  renderer.setSize(innerWidth, innerHeight);\n});"),
]
Q_HTML = ["write html for {d}", "how do i make {d}?", "give me an html page with {d}",
          "create a web page showing {d}", "html: {d}", "can you write {d} in html?"]
Q_CSS = ["how do i {d} in css?", "css for: {d}", "write css to {d}", "style a page to {d}"]
Q_JS = ["how do i {d}?", "write javascript to {d}", "js: {d}", "show me code to {d}"]
Q_THREE = ["show me {d}", "three.js code for {d}", "how do i build {d}?", "how do i create {d}?"]

for table, qs, lang in ((HTML, Q_HTML, "HTML"), (CSS, Q_CSS, "CSS"), (JS, Q_JS, "JavaScript"), (THREE, Q_THREE, "three.js")):
    for desc, code in table:
        for q in qs:
            rows.append(ex(q.format(d=desc), f"Here is {lang} that does that:\n\n```\n{code}\n```"))

# ---- (c) identity / capability Q&A (project-authored facts) --------------
IDENT = [
    ("hi", "Hello. I am Boxz, a small language model built from scratch by this project."),
    ("hi there", "Hi. I am Boxz. Ask me for HTML, CSS, JavaScript or three.js and I will write some."),
    ("hello", "Hello. I am Boxz, a tiny transformer trained from scratch without PyTorch."),
    ("who are you?", "I am Boxz, a decoder-only transformer language model. My weights were trained by this project's own NumPy autograd engine."),
    ("what are you?", "I am Boxz, a small language model trained from scratch on public-domain text and MIT-licensed code."),
    ("what can you do?", "I can write HTML, CSS, JavaScript and three.js, and I can explain what I know. I am small, so keep requests simple."),
    ("can you help me code?", "Yes. Ask for a small page, a style, or a snippet and I will write it."),
    ("what is html?", "HTML is the markup language that describes the structure of a web page: headings, paragraphs, links, images and containers."),
    ("what is css?", "CSS is the language that styles a page: colours, spacing, layout, borders and animation."),
    ("what is javascript?", "JavaScript is the programming language that runs in the browser and makes a page interactive."),
    ("what is three.js?", "three.js is a JavaScript library for 3D graphics on the web. You create a scene, a camera and a renderer, then draw meshes."),
    ("thanks", "You are welcome."),
    ("thank you", "Happy to help."),
    ("bye", "Goodbye."),
]
for q, a in IDENT:
    rows.append(ex(q, a))

OUT.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
print(f"wrote {len(rows)} instruction examples -> {OUT}")

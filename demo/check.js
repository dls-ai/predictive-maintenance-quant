// node demo/check.js  -> browser model must agree with Python on every window and 2000 random inputs.
const fs = require("fs"), path = require("path");
const { classify } = require("./qsvm.js");
const MODEL = new Function(fs.readFileSync(path.join(__dirname, "model.js"), "utf8") + "; return MODEL;")();
const C = JSON.parse(fs.readFileSync(path.join(__dirname, "check.json"), "utf8"));
const bad = C.x.filter((x, i) => classify(MODEL, x).state !== C.y[i]).length;
console.log(`${C.x.length - bad}/${C.x.length} match Python`);
if (bad) process.exit(1);

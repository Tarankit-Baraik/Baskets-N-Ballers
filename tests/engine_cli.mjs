// Reads game states as JSON on stdin and prints what the browser engine says. Used by test_core.py.
import { readFileSync } from "node:fs";
import { quote } from "../web/engine.js";
const model = JSON.parse(readFileSync(new URL("../web/artifacts/engine.json", import.meta.url)));
console.log(JSON.stringify(JSON.parse(readFileSync(0, "utf8")).map(s => quote(model, s))));

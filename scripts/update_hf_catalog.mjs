#!/usr/bin/env node
// Rebuilds akte's task catalog (src/akte/data/) from Hugging Face's task
// list, the @huggingface/tasks npm package.
//
// The package's code is never run. Its compiled files are parsed with acorn, and
// only literal values (objects, arrays, strings, numbers, booleans) are read.
//
// Usage, from the repository root:
//   npm install --prefix scripts                          # once, installs acorn
//   node scripts/update_hf_catalog.mjs                    # latest published version
//   node scripts/update_hf_catalog.mjs --version 0.22.67  # a specific version
//   node scripts/update_hf_catalog.mjs --package-dir DIR  # an already extracted package

import { parse } from "acorn";
import { execFileSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

const here = path.dirname(fileURLToPath(import.meta.url));

function readArgs(argv) {
	const opts = { version: "latest", packageDir: null, out: path.resolve(here, "../src/akte/data") };
	for (let i = 0; i < argv.length; i++) {
		const flag = argv[i];
		const value = argv[i + 1];
		if (flag === "--version") opts.version = value;
		else if (flag === "--package-dir") opts.packageDir = path.resolve(value);
		else if (flag === "--out") opts.out = path.resolve(value);
		else throw new Error(`unknown argument: ${flag}`);
		i++;
	}
	return opts;
}

function download(version) {
	const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "hf-tasks-"));
	// `npm pack` only downloads the tarball; it runs no install scripts.
	const output = execFileSync("npm", ["pack", `@huggingface/tasks@${version}`, "--silent", "--pack-destination", tmp], {
		encoding: "utf8",
	});
	const tarball = output.trim().split("\n").pop();
	execFileSync("tar", ["-xzf", path.join(tmp, tarball), "-C", tmp]);
	return path.join(tmp, "package");
}

function parseFile(file) {
	return parse(fs.readFileSync(file, "utf8"), { ecmaVersion: "latest", sourceType: "module" });
}

/** Turn a literal AST node into a plain value. Anything that would need code to run is rejected. */
function literal(node) {
	switch (node.type) {
		case "ObjectExpression": {
			const value = {};
			for (const prop of node.properties) {
				if (prop.type !== "Property" || prop.computed || prop.kind !== "init") {
					throw new Error(`unsupported object property at offset ${prop.start}`);
				}
				const key = prop.key.type === "Identifier" ? prop.key.name : String(prop.key.value);
				value[key] = literal(prop.value);
			}
			return value;
		}
		case "ArrayExpression":
			return node.elements.map(literal);
		case "Literal":
			return node.value;
		case "TemplateLiteral":
			if (node.expressions.length === 0) return node.quasis.map((q) => q.value.cooked).join("");
			break;
		case "UnaryExpression":
			if (node.operator === "-" && node.argument.type === "Literal") return -node.argument.value;
			break;
		case "BinaryExpression":
			if (node.operator === "+") return literal(node.left) + literal(node.right);
			break;
		case "Identifier":
			if (node.name === "undefined") return undefined;
			break;
	}
	throw new Error(`not a literal value (${node.type}) at offset ${node.start}`);
}

/** The initial value of `const NAME = ...` or `export const NAME = ...`. */
function constant(ast, name) {
	for (const statement of ast.body) {
		const decl = statement.type === "ExportNamedDeclaration" ? statement.declaration : statement;
		if (decl?.type !== "VariableDeclaration") continue;
		for (const d of decl.declarations) {
			if (d.id.type === "Identifier" && d.id.name === name) return d.init;
		}
	}
	throw new Error(`constant ${name} not found`);
}

function readJson(file) {
	return JSON.parse(fs.readFileSync(file, "utf8"));
}

function main() {
	const opts = readArgs(process.argv.slice(2));
	const pkgDir = opts.packageDir ?? download(opts.version);
	const pkg = readJson(path.join(pkgDir, "package.json"));
	const dist = path.join(pkgDir, "dist", "esm");

	// 1. The task list: ids, names, modalities and subtasks.
	const pipelinesAst = parseFile(path.join(dist, "pipelines.js"));
	const modalities = literal(constant(pipelinesAst, "MODALITY_LABELS"));
	const pipelines = literal(constant(pipelinesAst, "PIPELINE_DATA"));

	// 2. Task pages: summary, suggested metrics, example datasets and models.
	const indexFile = path.join(dist, "tasks", "index.js");
	const indexAst = parseFile(indexFile);
	const libraries = literal(constant(indexAst, "TASKS_MODEL_LIBRARIES"));
	const imports = {}; // local name -> data.js path
	for (const statement of indexAst.body) {
		if (statement.type !== "ImportDeclaration") continue;
		const spec = statement.specifiers.find((s) => s.type === "ImportDefaultSpecifier");
		if (spec && statement.source.value.endsWith("/data.js")) {
			imports[spec.local.name] = path.resolve(path.dirname(indexFile), statement.source.value);
		}
	}
	const placeholder = imports.placeholder;
	const pages = {}; // task id -> data.js path, or null when the task has no page
	for (const prop of constant(indexAst, "TASKS_DATA").properties) {
		const id = prop.key.type === "Identifier" ? prop.key.name : prop.key.value;
		const call = prop.value;
		if (call.type === "Identifier" && call.name === "undefined") {
			pages[id] = null;
		} else if (call.type === "CallExpression" && call.callee.name === "getData") {
			pages[id] = call.arguments[1] ? imports[call.arguments[1].name] : placeholder;
		} else {
			throw new Error(`unexpected TASKS_DATA entry for ${id}`);
		}
	}

	// 3. Inference specs: JSON Schemas for each task's input and output.
	const srcTasks = path.join(pkgDir, "src", "tasks");
	const specOut = path.join(opts.out, "hf_specs");
	fs.rmSync(specOut, { recursive: true, force: true });
	fs.mkdirSync(specOut, { recursive: true });
	fs.copyFileSync(path.join(srcTasks, "common-definitions.json"), path.join(specOut, "common-definitions.json"));

	const tasks = {};
	for (const [id, info] of Object.entries(pipelines)) {
		const pageFile = pages[id];
		const page = pageFile ? literal(constant(parseFile(pageFile), "taskData")) : null;
		const isPlaceholder = !page || page.isPlaceholder === true;

		const spec = {};
		for (const which of ["input", "output"]) {
			const file = path.join(srcTasks, id, "spec", `${which}.json`);
			if (!fs.existsSync(file)) continue;
			readJson(file); // must be valid JSON
			fs.mkdirSync(path.join(specOut, id), { recursive: true });
			fs.copyFileSync(file, path.join(specOut, id, `${which}.json`));
			spec[which] = `hf_specs/${id}/${which}.json`;
		}

		tasks[id] = {
			name: info.name,
			modality: info.modality,
			subtasks: (info.subtasks ?? []).map((s) => ({ id: s.type, name: s.name })),
			summary: isPlaceholder ? "" : page.summary,
			metrics: isPlaceholder ? [] : page.metrics.map((m) => ({ name: m.id, description: m.description })),
			libraries: libraries[id] ?? [],
			example_datasets: isPlaceholder ? [] : page.datasets.map((d) => d.id),
			example_models: isPlaceholder ? [] : page.models.map((m) => m.id),
			spec: Object.keys(spec).length ? spec : null,
			hidden_on_hub: Boolean(info.hideInModels),
			has_task_page: !isPlaceholder,
		};
	}

	const catalog = {
		source: {
			package: pkg.name,
			version: pkg.version,
			license: pkg.license,
			url: "https://github.com/huggingface/huggingface.js/tree/main/packages/tasks",
			note: "Converted by scripts/update_hf_catalog.mjs. Task ids match the Hub's pipeline_tag values.",
		},
		modalities,
		tasks,
	};
	fs.mkdirSync(opts.out, { recursive: true });
	fs.writeFileSync(path.join(opts.out, "hf_tasks.json"), JSON.stringify(catalog, null, 2) + "\n");
	fs.copyFileSync(path.join(pkgDir, "LICENSE"), path.join(opts.out, "HF_TASKS_LICENSE"));

	const all = Object.values(tasks);
	console.log(`${pkg.name}@${pkg.version}: ${all.length} tasks`);
	console.log(`  with a task page (summary, metrics): ${all.filter((t) => t.has_task_page).length}`);
	console.log(`  with input/output specs: ${all.filter((t) => t.spec).length}`);
	console.log(`  subtasks: ${all.reduce((n, t) => n + t.subtasks.length, 0)}`);
	console.log(`wrote ${path.join(opts.out, "hf_tasks.json")}`);
}

main();

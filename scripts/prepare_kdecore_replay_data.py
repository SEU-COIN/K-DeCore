#!/usr/bin/env python3
"""Prepare replay data for the public K-DeCore release.

The upstream repository contains the pieces for memory construction and pseudo
sample generation, but does not wire them into a runnable training flow.  This
script keeps the original data immutable and builds a separate replay-enabled
data directory.
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import os
import random
import re
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any


SYSTEM_PROMPT = (
    "You are an AI assistant that specializes in analyzing and reasoning over "
    "structured information. You will be given a task, optionally with some "
    "structured knowledge input. Your answer must strictly adhere to the output "
    "format, if specified."
)

QGEN_SYSTEM_PROMPT = (
    "You are an AI assistant that transforms formal query statements and schema "
    "context into fluent, answer-equivalent natural-language questions."
)

QGEN_PROMPT = """Read the formal query and its schema context, then write one concise English question that would be answered by executing the query.

query:
{query}

schema:
{schema}

Only output the question. Do not include explanations, labels, code fences, or metadata."""

STRUCTURE_SYNTHESIS_SYSTEM_PROMPT = (
    "You are an expert in logical query expression synthesis. You merge query "
    "skeletons into one valid skeleton that preserves their structural style."
)

STRUCTURE_SYNTHESIS_PROMPT = """Merge the following simple query skeletons into one more complex skeleton in the same formal language.

{examples}

Only output the composed skeleton. Do not include explanations, labels, code fences, or metadata."""

TASKS: list[dict[str, Any]] = [
    {
        "id": 1,
        "folder": "task1",
        "name": "grailqa",
        "train1": "grailqa_train1.json",
        "train2": "grailqa_train2.json",
        "qgen": "grailqa_qgen.json",
    },
    {
        "id": 2,
        "folder": "task2",
        "name": "mtop",
        "train1": "mtop_train1.json",
        "train2": "mtop_train2.json",
        "qgen": "mtop_qgen.json",
    },
    {
        "id": 3,
        "folder": "task3",
        "name": "spider_with_cell",
        "train1": "spider_train1.json",
        "train2": "spider_train2.json",
        "qgen": "spider_qgen.json",
    },
    {
        "id": 4,
        "folder": "task4",
        "name": "compwebq",
        "train1": "compwebq_train1.json",
        "train2": "compwebq_train2.json",
        "qgen": "compwebq_qgen.json",
    },
]


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def write_text(text: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def clone_sample(sample: dict[str, Any], **meta: Any) -> dict[str, Any]:
    out = copy.deepcopy(sample)
    out.update(meta)
    return out


def extract_stage2_schema_question(task_id: int, instruction: str) -> tuple[str, str]:
    if task_id == 2:
        schema_patterns = [
            r"API specification:\s*\n+(.*?)\n+\s*natural language query:",
            r"API specification:\s*\n+(.*?)\n+\s*query:",
        ]
        q_patterns = [
            r"natural language query:\s*\n+(.*)$",
            r"query:\s*\n+(.*)$",
        ]
    elif task_id == 3:
        schema_patterns = [r"database schema\.\s*schema:\s*\n+(.*?)\n+\s*question:"]
        q_patterns = [r"question:\s*\n+(.*)$"]
    else:
        schema_patterns = [r"schema:\s*\n+(.*?)\n+\s*question:"]
        q_patterns = [r"question:\s*\n+(.*)$"]

    schema = ""
    question = ""
    for pattern in schema_patterns:
        m = re.search(pattern, instruction, re.S | re.I)
        if m:
            schema = m.group(1).strip()
            break
    for pattern in q_patterns:
        m = re.search(pattern, instruction, re.S | re.I)
        if m:
            question = m.group(1).strip()
            break
    if not schema:
        m = re.search(r"schema:\s*\n+(.*?)\n+\s*(?:question|natural language query):", instruction, re.S | re.I)
        if m:
            schema = m.group(1).strip()
    if not question:
        parts = re.split(r"(?:question|natural language query):\s*\n+", instruction, flags=re.I)
        if len(parts) > 1:
            question = parts[-1].strip()
    return schema, question


def build_stage2_instruction(task_id: int, schema: str, question: str) -> str:
    if task_id == 1:
        return (
            "Given a list of knowledge graph schema items, write the question as an "
            f"s-expression that can be used to find the answer. schema:\n\n{schema}\n\n\n"
            f"question:\n\n{question}"
        )
    if task_id == 2:
        return (
            "Convert the following natural language query to an API call in Task Oriented "
            "Parsing (TOP) representation using the following API specification. API "
            f"specification:\n\n{schema}\n\n\nnatural language query:\n\n{question}"
        )
    if task_id == 3:
        return (
            "Your task is to convert the following question to an SQL query using the "
            f"following database schema. schema:\n\n{schema}\n\n\nquestion:\n\n{question}"
        )
    return (
        "Given the list of schema items, write an SPARQL query that can be used to find "
        f"the answer to the following question. schema:\n\n{schema}\n\n\nquestion:\n\n{question}"
    )


def build_qgen_prompt(schema: str, query: str) -> str:
    return QGEN_PROMPT.format(schema=schema.strip(), query=query.strip())


def prepare_qgen(args: argparse.Namespace) -> None:
    source = Path(args.source_data_root)
    out = Path(args.qgen_data_root)
    if args.force and out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)

    info: dict[str, Any] = {}
    report: dict[str, Any] = {"source_data_root": str(source), "tasks": {}}
    for task in TASKS:
        tid = task["id"]
        raw = read_json(source / task["folder"] / task["train2"])
        qgen_samples = []
        skipped = 0
        for idx, sample in enumerate(raw):
            schema, question = extract_stage2_schema_question(tid, sample["instruction"])
            query = str(sample.get("output", "")).strip()
            if not schema or not question or not query:
                skipped += 1
                continue
            qgen_samples.append(
                {
                    "instruction": build_qgen_prompt(schema, query),
                    "input": "",
                    "output": question,
                    "system": QGEN_SYSTEM_PROMPT,
                    "source_task": task["name"],
                    "source_index": idx,
                    "source_query": query,
                    "source_schema": schema,
                }
            )

        rel = f"{task['folder']}/{task['qgen']}"
        write_json(qgen_samples, out / rel)
        info[f"task{tid}_qgen"] = {
            "file_name": rel,
            "columns": {
                "prompt": "instruction",
                "system": "system",
                "query": "input",
                "response": "output",
            },
        }
        report["tasks"][f"task{tid}"] = {
            "task_name": task["name"],
            "samples": len(qgen_samples),
            "skipped": skipped,
            "file": rel,
        }

    write_json(info, out / "dataset_info.json")
    write_json(report, out / "qgen_data_report.json")
    print(f"Wrote question-generation data to {out}")


def mean_pooling(model_output: Any, attention_mask: Any) -> Any:
    import torch

    token_embeddings = model_output.last_hidden_state
    mask = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    summed = torch.sum(token_embeddings * mask, dim=1)
    counts = torch.clamp(mask.sum(dim=1), min=1e-9)
    return summed / counts


def embed_texts(texts: list[str], model_path: str, batch_size: int = 32) -> np.ndarray:
    import numpy as np
    import torch
    from tqdm import tqdm
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModel.from_pretrained(model_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    all_embs = []
    for i in tqdm(range(0, len(texts), batch_size), desc="embedding"):
        batch = texts[i : i + batch_size]
        enc = tokenizer(batch, padding=True, truncation=True, return_tensors="pt").to(device)
        with torch.no_grad():
            out = model(**enc)
            embs = mean_pooling(out, enc.attention_mask)
            embs = torch.nn.functional.normalize(embs, p=2, dim=1)
        all_embs.append(embs.cpu().numpy())
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return np.vstack(all_embs)


def select_representatives(
    samples: list[dict[str, Any]],
    texts: list[str],
    count: int,
    model_path: str,
    random_state: int,
) -> list[dict[str, Any]]:
    import numpy as np
    from sklearn.cluster import KMeans
    from sklearn.metrics.pairwise import cosine_similarity

    if count <= 0 or not samples:
        return []
    if len(samples) <= count:
        return [clone_sample(s, source_index=s.get("source_index", i)) for i, s in enumerate(samples)]

    embs = embed_texts(texts, model_path)
    kmeans = KMeans(n_clusters=count, random_state=random_state, n_init=10).fit(embs)
    labels = kmeans.labels_
    centers = kmeans.cluster_centers_

    selected: list[dict[str, Any]] = []
    used: set[int] = set()
    for cluster_id in range(count):
        idxs = np.where(labels == cluster_id)[0]
        if len(idxs) == 0:
            continue
        sims = cosine_similarity(embs[idxs], centers[cluster_id][None])
        best = int(idxs[int(sims.argmax())])
        used.add(best)
        selected.append(clone_sample(samples[best], source_index=samples[best].get("source_index", best)))

    if len(selected) < count:
        for idx in np.argsort(np.linalg.norm(embs - embs.mean(axis=0), axis=1)):
            idx = int(idx)
            if idx not in used:
                selected.append(clone_sample(samples[idx], source_index=samples[idx].get("source_index", idx)))
                used.add(idx)
            if len(selected) >= count:
                break
    return selected[:count]


FREEBASE_ENTITY_RE = re.compile(r"\b(?:m|g|d)\.[A-Za-z0-9_]+\b")
PLACEHOLDER_RE = re.compile(r"\[[A-Z]\d+\]")


def parse_schema_items(schema: str) -> tuple[set[str], set[str], set[str]]:
    entities, tables, columns = set(), set(), set()
    for segment in schema.split("|"):
        segment = segment.strip()
        if not segment:
            continue
        if ":" in segment:
            left, right = segment.split(":", 1)
            left = left.strip()
            right = right.strip()
            if FREEBASE_ENTITY_RE.fullmatch(right):
                entities.add(right)
                continue
            if FREEBASE_ENTITY_RE.fullmatch(left):
                entities.add(left)
                continue
            tables.add(left)
            for col in re.split(r",\s*", right):
                col = col.strip()
                if not col:
                    continue
                columns.add(f"{left}.{col}")
                columns.add(col)
        else:
            item = segment.strip()
            if FREEBASE_ENTITY_RE.fullmatch(item):
                entities.add(item)
            else:
                tables.add(item)
    return entities, tables, columns


def add_element(elements: dict[str, str], prefix: str, value: str, reverse: dict[str, str]) -> str:
    if value in reverse:
        return reverse[value]
    idx = 1 + sum(1 for key in elements if key.startswith(prefix))
    key = f"{prefix}{idx}"
    elements[key] = value
    reverse[value] = key
    return key


def skeletonize_grailqa(query: str, schema: str) -> tuple[str, dict[str, str]]:
    _, tables, columns = parse_schema_items(schema)
    elements: dict[str, str] = {}
    reverse: dict[str, str] = {}

    def ent_repl(match: re.Match[str]) -> str:
        return f"[{add_element(elements, 'E', match.group(0), reverse)}]"

    text = FREEBASE_ENTITY_RE.sub(ent_repl, query)
    tokens = sorted(tables | columns, key=len, reverse=True)
    for token in tokens:
        if not token or token in {"type", "float", "datetime"}:
            continue
        prefix = "T" if token in tables else "C"

        def token_repl(match: re.Match[str]) -> str:
            del match
            return f"[{add_element(elements, prefix, token, reverse)}]"

        text = re.sub(rf"(?<![A-Za-z0-9_.]){re.escape(token)}(?![A-Za-z0-9_.])", token_repl, text)
    return text.strip(), elements


def skeletonize_mtop(query: str, schema: str) -> tuple[str, dict[str, str]]:
    del schema
    elements: dict[str, str] = {}
    reverse: dict[str, str] = {}

    def intent_repl(match: re.Match[str]) -> str:
        return f"[{add_element(elements, 'T', match.group(0), reverse)}]"

    def slot_repl(match: re.Match[str]) -> str:
        return f"[{add_element(elements, 'C', match.group(0), reverse)}]"

    text = re.sub(r"IN:[A-Z_]+", intent_repl, query)
    text = re.sub(r"SL:[A-Z_]+", slot_repl, text)
    return text.strip(), elements


SQL_KEYWORDS = {
    "select",
    "from",
    "where",
    "and",
    "or",
    "join",
    "on",
    "group",
    "by",
    "order",
    "having",
    "limit",
    "asc",
    "desc",
    "count",
    "sum",
    "avg",
    "min",
    "max",
    "distinct",
    "in",
    "not",
    "like",
    "between",
    "as",
    "union",
    "intersect",
    "except",
}


def skeletonize_sql(query: str, schema: str) -> tuple[str, dict[str, str]]:
    _, tables, columns = parse_schema_items(schema)
    elements: dict[str, str] = {}
    reverse: dict[str, str] = {}
    text = query

    def val_repl(match: re.Match[str]) -> str:
        return f"[{add_element(elements, 'V', match.group(0), reverse)}]"

    text = re.sub(r"'[^']*'|\"[^\"]*\"", val_repl, text)
    text = re.sub(r"(?<=[<>=]\s)\d+(?:\.\d+)?", val_repl, text)

    tokens = sorted(tables | columns, key=len, reverse=True)
    for token in tokens:
        if not token or token.lower() in SQL_KEYWORDS:
            continue
        prefix = "T" if token in tables else "C"

        def token_repl(match: re.Match[str]) -> str:
            del match
            return f"[{add_element(elements, prefix, token, reverse)}]"

        text = re.sub(rf"(?<![A-Za-z0-9_]){re.escape(token)}(?![A-Za-z0-9_])", token_repl, text)
    return text.strip(), elements


def skeletonize_sparql(query: str, schema: str) -> tuple[str, dict[str, str]]:
    _, tables, columns = parse_schema_items(schema)
    elements: dict[str, str] = {}
    reverse: dict[str, str] = {}

    def ent_repl(match: re.Match[str]) -> str:
        value = match.group(0).split("ns:", 1)[-1]
        return f"[{add_element(elements, 'E', f'ns:{value}', reverse)}]"

    text = re.sub(r"ns:(?:m|g|d)\.[A-Za-z0-9_]+", ent_repl, query)

    def pred_repl(match: re.Match[str]) -> str:
        core = match.group(1)
        if core in columns:
            return f"[{add_element(elements, 'C', f'ns:{core}', reverse)}]"
        if core in tables:
            return f"[{add_element(elements, 'T', f'ns:{core}', reverse)}]"
        if "." in core and core.rsplit(".", 1)[0] in tables:
            return f"[{add_element(elements, 'C', f'ns:{core}', reverse)}]"
        return match.group(0)

    text = re.sub(r"ns:([A-Za-z0-9_.]+)", pred_repl, text)
    return " ".join(text.split()), elements


def skeletonize(task_id: int, query: str, schema: str) -> tuple[str, dict[str, str]]:
    if task_id == 1:
        return skeletonize_grailqa(query, schema)
    if task_id == 2:
        return skeletonize_mtop(query, schema)
    if task_id == 3:
        return skeletonize_sql(query, schema)
    return skeletonize_sparql(query, schema)


def fill_skeleton(skeleton: str, elements: dict[str, str]) -> str:
    text = skeleton
    for key in sorted(elements, key=lambda k: (-len(k), k)):
        text = text.replace(f"[{key}]", elements[key])
    return text


def format_task4_query(query: str) -> str:
    query = query.strip()
    if query.startswith("PREFIX"):
        return query
    if query.startswith("SELECT"):
        return "PREFIX ns: <http://rdf.freebase.com/ns/>\n" + query
    if not query.startswith("{"):
        query = "{\n" + query
    if not query.endswith("}"):
        query = query + "\n}"
    return "PREFIX ns: <http://rdf.freebase.com/ns/>\nSELECT DISTINCT ?x\nWHERE " + query


def build_skeleton_entries(source_data_root: Path) -> dict[int, list[dict[str, Any]]]:
    by_task: dict[int, list[dict[str, Any]]] = {}
    for task in TASKS:
        tid = task["id"]
        data = read_json(source_data_root / task["folder"] / task["train2"])
        entries = []
        for idx, sample in enumerate(data):
            schema, question = extract_stage2_schema_question(tid, sample["instruction"])
            query = str(sample.get("output", "")).strip()
            if not schema or not query:
                continue
            skel, elements = skeletonize(tid, query, schema)
            if not elements or PLACEHOLDER_RE.search(skel) is None:
                continue
            entries.append(
                {
                    "source_index": idx,
                    "task_id": tid,
                    "task_name": task["name"],
                    "schema": schema,
                    "question": question,
                    "query": query,
                    "skeleton": skel,
                    "elements": elements,
                    "signature": sorted(elements.keys()),
                    "sample": sample,
                }
            )
        by_task[tid] = entries
    return by_task


def validate_query(task_id: int, query: str) -> tuple[bool, list[str]]:
    problems = []
    body_for_resource_checks = re.sub(r"<[^>]+>", "", query)
    if PLACEHOLDER_RE.search(query):
        problems.append("unfilled_placeholder")
    if task_id == 1:
        if query.count("(") != query.count(")"):
            problems.append("unbalanced_parentheses")
        if not query.strip().startswith("("):
            problems.append("not_s_expression")
    elif task_id == 2:
        if query.count("[") != query.count("]"):
            problems.append("unbalanced_brackets")
        if "[IN:" not in query:
            problems.append("missing_intent")
    elif task_id == 3:
        if not query.lower().strip().startswith("select"):
            problems.append("not_select_sql")
        try:
            from sql_metadata import Parser

            Parser(query).tables
        except ModuleNotFoundError:
            pass
        except Exception as exc:  # pragma: no cover - depends on generated SQL
            problems.append(f"sql_parse_error:{type(exc).__name__}")
    else:
        if "SELECT" not in query.upper() or "WHERE" not in query.upper():
            problems.append("not_select_sparql")
        if query.count("{") != query.count("}"):
            problems.append("unbalanced_braces")
        if re.search(r"(?<![:A-Za-z0-9_])(?:m|g|d)\.[A-Za-z0-9_]+", body_for_resource_checks):
            problems.append("bare_freebase_id")
        if re.search(
            r"(?<![:A-Za-z0-9_])(?:[a-z_]+\.){2,}[A-Za-z_][A-Za-z0-9_]*(?![A-Za-z0-9_])",
            body_for_resource_checks,
        ):
            problems.append("bare_freebase_relation")
    return not problems, problems


def clean_question(text: str) -> str:
    text = text.strip()
    text = re.sub(r"^```[a-zA-Z]*", "", text).strip()
    text = text.replace("```", "").strip()
    text = re.sub(r"^(question|answer|output)\s*:\s*", "", text, flags=re.I).strip()
    text = text.split("\n", 1)[0].strip()
    text = text.strip("\"'` ")
    if "." in text and "?" not in text:
        first = text.split(".", 1)[0].strip()
        if len(first) > 8:
            text = first
    if text and not text.endswith("?"):
        text = text.rstrip(".") + "?"
    return text


def question_quality(question: str) -> tuple[bool, list[str]]:
    problems = []
    if len(question) < 8:
        problems.append("too_short")
    if len(question) > 240:
        problems.append("too_long")
    if not question.endswith("?"):
        problems.append("missing_question_mark")
    if re.search(
        r"\b(query|schema|sparql|sql|s-expression|api specification|api call|"
        r"task oriented parsing|top representation|formal query)\b",
        question,
        re.I,
    ):
        problems.append("mentions_formal_artifact")
    if not re.search(r"[A-Za-z]", question):
        problems.append("no_alpha")
    return not problems, problems


def load_qgen_model(base_model_path: str, adapter_path: str):
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(base_model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    base = AutoModelForCausalLM.from_pretrained(
        base_model_path,
        device_map="auto",
        torch_dtype="auto",
        trust_remote_code=True,
    )
    model = PeftModel.from_pretrained(base, adapter_path, device_map="auto")
    model.eval()
    return tokenizer, model


def load_base_generation_model(base_model_path: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(base_model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        base_model_path,
        device_map="auto",
        torch_dtype="auto",
        trust_remote_code=True,
    )
    model.eval()
    return tokenizer, model


def render_qgen_chat(tokenizer: Any, prompt: str) -> str:
    messages = [
        {"role": "system", "content": QGEN_SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]
    if hasattr(tokenizer, "apply_chat_template"):
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return f"{QGEN_SYSTEM_PROMPT}\n\nUser:\n{prompt}\n\nAssistant:\n"


def render_structure_chat(tokenizer: Any, prompt: str) -> str:
    messages = [
        {"role": "system", "content": STRUCTURE_SYNTHESIS_SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]
    if hasattr(tokenizer, "apply_chat_template"):
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return f"{STRUCTURE_SYNTHESIS_SYSTEM_PROMPT}\n\nUser:\n{prompt}\n\nAssistant:\n"


def clean_skeleton(text: str) -> str:
    text = text.strip()
    text = re.sub(r"^```[a-zA-Z]*", "", text).strip()
    text = text.replace("```", "").strip()
    text = re.sub(r"^(composed skeleton|synthetic structure|output)\s*:\s*", "", text, flags=re.I).strip()
    return text.strip("\"'` ")


def generate_structure(tokenizer: Any, model: Any, skeletons: list[str], seed: int) -> str:
    import torch

    examples = "\n\n".join(f"Skeleton {i + 1}:\n{skeleton}" for i, skeleton in enumerate(skeletons))
    prompt = STRUCTURE_SYNTHESIS_PROMPT.format(examples=examples)
    text = render_structure_chat(tokenizer, prompt)
    inputs = tokenizer(text, return_tensors="pt")
    device = next(model.parameters()).device
    inputs = {k: v.to(device) for k, v in inputs.items()}
    torch.manual_seed(seed)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=160,
            do_sample=True,
            temperature=0.2,
            top_p=0.9,
            top_k=50,
            repetition_penalty=1.05,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    decoded = tokenizer.decode(out[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True)
    return clean_skeleton(decoded)


def generate_question(tokenizer: Any, model: Any, schema: str, query: str, seed: int) -> tuple[str, dict[str, Any]]:
    import torch

    prompt = build_qgen_prompt(schema, query)
    text = render_qgen_chat(tokenizer, prompt)
    inputs = tokenizer(text, return_tensors="pt")
    device = next(model.parameters()).device
    inputs = {k: v.to(device) for k, v in inputs.items()}
    attempts = [
        {"do_sample": False, "num_beams": 3, "temperature": None},
        {"do_sample": True, "num_beams": 1, "temperature": 0.4},
    ]
    best = ""
    best_meta: dict[str, Any] = {}
    for attempt_id, params in enumerate(attempts, 1):
        torch.manual_seed(seed + attempt_id)
        gen_kwargs = {
            "max_new_tokens": 80,
            "top_p": 0.9,
            "top_k": 50,
            "repetition_penalty": 1.08,
            "pad_token_id": tokenizer.pad_token_id,
            "eos_token_id": tokenizer.eos_token_id,
        }
        gen_kwargs.update({k: v for k, v in params.items() if v is not None})
        with torch.no_grad():
            out = model.generate(**inputs, **gen_kwargs)
        decoded = tokenizer.decode(out[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True)
        question = clean_question(decoded)
        ok, problems = question_quality(question)
        best = question
        best_meta = {"attempt": attempt_id, "raw": decoded, "problems": problems}
        if ok:
            return question, best_meta
    return best, best_meta


def maybe_validate_sparql(query: str, endpoint: str | None) -> tuple[bool, str | None, int | None]:
    if not endpoint:
        return True, None, None
    try:
        from SPARQLWrapper import JSON, SPARQLWrapper

        sparql = SPARQLWrapper(endpoint)
        sparql.setQuery(query)
        sparql.setReturnFormat(JSON)
        sparql.setTimeout(8)
        result = sparql.query().convert()
        bindings = result.get("results", {}).get("bindings", [])
        return True, None, len(bindings)
    except Exception as exc:  # pragma: no cover - depends on endpoint
        return False, f"{type(exc).__name__}: {exc}", None


def make_pseudo_candidates(
    task: dict[str, Any],
    entries: list[dict[str, Any]],
    pool_size: int,
    rng: random.Random,
    structure_tokenizer: Any | None = None,
    structure_model: Any | None = None,
    structure_sample_size: int = 5,
    seed: int = 3407,
    max_attempts: int = 80,
) -> list[dict[str, Any]]:
    tid = task["id"]
    buckets: dict[tuple[str, ...], list[dict[str, Any]]] = defaultdict(list)
    for entry in entries:
        buckets[tuple(entry["signature"])].append(entry)

    candidates: list[dict[str, Any]] = []
    bucket_items = list(buckets.items())
    rng.shuffle(bucket_items)

    if structure_tokenizer is not None and structure_model is not None:
        attempts = 0
        for signature, group in bucket_items:
            if len(group) < 2:
                continue
            while attempts < max_attempts and len(candidates) < pool_size:
                attempts += 1
                sample_size = min(structure_sample_size, len(group))
                structure_sources = rng.sample(group, sample_size)
                element_src = rng.choice(group)
                skeleton = generate_structure(
                    structure_tokenizer,
                    structure_model,
                    [item["skeleton"] for item in structure_sources],
                    seed + tid * 10000 + attempts,
                )
                if PLACEHOLDER_RE.search(skeleton) is None:
                    continue
                query = fill_skeleton(skeleton, element_src["elements"])
                if tid == 4:
                    query = format_task4_query(query)
                ok, problems = validate_query(tid, query)
                if not ok:
                    continue
                candidates.append(
                    {
                        "task_id": tid,
                        "task_name": task["name"],
                        "signature": list(signature),
                        "schema": element_src["schema"],
                        "query": query,
                        "skeleton": skeleton,
                        "elements": element_src["elements"],
                        "skeleton_source_index": structure_sources[0]["source_index"],
                        "skeleton_source_indices": [item["source_index"] for item in structure_sources],
                        "element_source_index": element_src["source_index"],
                        "synthesis_mode": "llm_structure",
                        "query_validation": {"ok": ok, "problems": problems},
                    }
                )
            if len(candidates) >= pool_size or attempts >= max_attempts:
                break

    for signature, group in bucket_items:
        if len(group) < 2:
            continue
        pair_attempts = 0
        while pair_attempts < len(group) * 4 and len(candidates) < max(pool_size * 3, pool_size):
            pair_attempts += 1
            skeleton_src, element_src = rng.sample(group, 2)
            if skeleton_src["skeleton"] == element_src["skeleton"]:
                continue
            query = fill_skeleton(skeleton_src["skeleton"], element_src["elements"])
            if tid == 4:
                query = format_task4_query(query)
            ok, problems = validate_query(tid, query)
            if not ok:
                continue
            candidates.append(
                {
                    "task_id": tid,
                    "task_name": task["name"],
                    "signature": list(signature),
                    "schema": element_src["schema"],
                    "query": query,
                    "skeleton": skeleton_src["skeleton"],
                    "elements": element_src["elements"],
                    "skeleton_source_index": skeleton_src["source_index"],
                    "element_source_index": element_src["source_index"],
                    "synthesis_mode": "skeleton_schema_swap",
                    "query_validation": {"ok": ok, "problems": problems},
                }
            )
            if len(candidates) >= pool_size:
                break
        if len(candidates) >= pool_size:
            break
    return candidates[:pool_size]


def build_pseudo_samples(
    args: argparse.Namespace,
    task: dict[str, Any],
    entries: list[dict[str, Any]],
    qgen_adapter: Path,
    rng: random.Random,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    import torch
    from tqdm import tqdm

    structure_tokenizer = structure_model = None
    if args.structure_synthesis == "llm":
        structure_base_model = args.structure_base_model or args.qgen_base_model
        structure_tokenizer, structure_model = load_base_generation_model(structure_base_model)
    try:
        candidates = make_pseudo_candidates(
            task,
            entries,
            args.pseudo_pool_size,
            rng,
            structure_tokenizer=structure_tokenizer,
            structure_model=structure_model,
            structure_sample_size=args.structure_sample_size,
            seed=args.seed,
            max_attempts=args.structure_max_attempts,
        )
    finally:
        if structure_model is not None:
            del structure_model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    if not candidates:
        raise RuntimeError(
            f"No syntactically valid pseudo candidates were generated for "
            f"task{task['id']} ({task['name']})."
        )

    tokenizer, model = load_qgen_model(args.qgen_base_model, str(qgen_adapter))
    scored: list[dict[str, Any]] = []
    for idx, candidate in enumerate(tqdm(candidates, desc=f"task{task['id']} qgen")):
        question, qmeta = generate_question(
            tokenizer,
            model,
            candidate["schema"],
            candidate["query"],
            seed=args.seed + task["id"] * 1000 + idx,
        )
        q_ok, q_problems = question_quality(question)
        sparql_ok, sparql_error, sparql_bindings = (True, None, None)
        if task["id"] == 4 and args.validate_sparql:
            sparql_ok, sparql_error, sparql_bindings = maybe_validate_sparql(
                candidate["query"], args.sparql_endpoint
            )

        score = 0
        score += 2 if q_ok else 0
        score += 2 if candidate["query_validation"]["ok"] else 0
        score += 2 if sparql_ok else 0
        score += 2 if sparql_bindings and sparql_bindings > 0 else 0
        score += 1 if 18 <= len(question) <= 180 else 0

        record = dict(candidate)
        record.update(
            {
                "question": question,
                "question_generation": qmeta,
                "question_quality": {"ok": q_ok, "problems": q_problems},
                "sparql_validation": {
                    "ok": sparql_ok,
                    "error": sparql_error,
                    "bindings": sparql_bindings,
                },
                "score": score,
            }
        )
        scored.append(record)

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    scored.sort(key=lambda x: (-x["score"], x["element_source_index"], x["skeleton_source_index"]))
    selected = [x for x in scored if x["question_quality"]["ok"] and x["query_validation"]["ok"]]
    if task["id"] == 4 and args.validate_sparql:
        selected = [x for x in selected if x["sparql_validation"]["ok"]]
        non_empty = [x for x in selected if (x["sparql_validation"].get("bindings") or 0) > 0]
        if non_empty:
            selected = non_empty
    selected = selected[: args.pseudo_per_task]
    if len(selected) < args.pseudo_per_task:
        good_questions = sum(1 for item in scored if item["question_quality"]["ok"])
        good_queries = sum(1 for item in scored if item["query_validation"]["ok"])
        good_sparql = sum(1 for item in scored if item["sparql_validation"]["ok"])
        raise RuntimeError(
            f"Only found {len(selected)}/{args.pseudo_per_task} valid pseudo samples for "
            f"task{task['id']} ({task['name']}); generated={len(scored)}, "
            f"valid_questions={good_questions}, valid_queries={good_queries}, "
            f"valid_sparql_or_query={good_sparql}. Refusing to replay low-quality pseudo data."
        )

    samples = []
    for rank, item in enumerate(selected):
        samples.append(
            {
                "instruction": build_stage2_instruction(task["id"], item["schema"], item["question"]),
                "input": "",
                "output": item["query"],
                "system": SYSTEM_PROMPT,
                "is_truncated": False,
                "task_name": task["name"],
                "memory_type": "stage2_pseudo",
                "source_task": task["name"],
                "source_task_id": task["id"],
                "source_index": item["element_source_index"],
                "skeleton_source_index": item["skeleton_source_index"],
                "pseudo_rank": rank,
            }
        )
    return samples, scored


def patch_split_scripts(data_root: Path, method_name: str, save_root: str | None = None) -> None:
    """Point generated stage-2 test builders at the current stage-1 save root."""
    for path in data_root.glob("task*/*_split_test.py"):
        text = path.read_text(encoding="utf-8")
        if save_root:
            text = re.sub(
                r'("schema_file":\s*")[^"]*/stage1/',
                rf'\1{save_root.rstrip("/")}/stage1/',
                text,
            )
        text = text.replace("/seq_lora/", f"/{method_name}/")
        text = text.replace("llama3/seq_lora", f"llama3/{method_name}")
        path.write_text(text, encoding="utf-8")


def patch_splits(args: argparse.Namespace) -> None:
    patch_split_scripts(Path(args.data_root), args.method_name, args.save_root)
    print(f"Patched split-test scripts under {args.data_root}")


def build_replay(args: argparse.Namespace) -> None:
    source = Path(args.source_data_root)
    out = Path(args.replay_data_root)
    memory_root = Path(args.memory_root)
    rng = random.Random(args.seed)

    if args.force and out.exists():
        shutil.rmtree(out)
    if not out.exists():
        shutil.copytree(source, out)
    memory_root.mkdir(parents=True, exist_ok=True)

    skeleton_entries = build_skeleton_entries(source)
    write_json(
        {
            f"task{tid}": {
                "count": len(entries),
                "sample": entries[0] if entries else None,
            }
            for tid, entries in skeleton_entries.items()
        },
        memory_root / "skeleton_summary.json",
    )

    stage1_memory: dict[int, list[dict[str, Any]]] = {}
    stage2_real_memory: dict[int, list[dict[str, Any]]] = {}
    stage2_pseudo_memory: dict[int, list[dict[str, Any]]] = {}
    pseudo_pools: dict[int, list[dict[str, Any]]] = {}

    for task in TASKS:
        tid = task["id"]
        print(f"\nSelecting memories for task{tid} ({task['name']})")
        train1 = read_json(source / task["folder"] / task["train1"])
        train2 = read_json(source / task["folder"] / task["train2"])

        mem1 = select_representatives(
            train1,
            [str(sample.get("output", "")) for sample in train1],
            args.stage1_memory_size,
            args.embedding_model,
            args.seed + tid,
        )
        mem1 = [
            clone_sample(
                sample,
                memory_type="stage1_schema",
                source_task=task["name"],
                source_task_id=tid,
            )
            for sample in mem1
        ]
        stage1_memory[tid] = mem1
        write_json(mem1, memory_root / f"task{tid}_stage1_schema_memory.json")

        entry_by_index = {entry["source_index"]: entry for entry in skeleton_entries[tid]}
        selectable = [
            clone_sample(
                entry["sample"],
                source_index=entry["source_index"],
                source_skeleton=entry["skeleton"],
            )
            for entry in skeleton_entries[tid]
        ]
        selectable_texts = [entry["skeleton"] for entry in skeleton_entries[tid]]
        real_mem = select_representatives(
            selectable,
            selectable_texts,
            args.real_memory_per_task,
            args.embedding_model,
            args.seed + 100 + tid,
        )
        real_mem = [
            clone_sample(
                sample,
                memory_type="stage2_real",
                source_task=task["name"],
                source_task_id=tid,
            )
            for sample in real_mem
        ]
        for sample in real_mem:
            source_index = sample.get("source_index")
            if source_index in entry_by_index:
                sample["source_skeleton"] = entry_by_index[source_index]["skeleton"]
        stage2_real_memory[tid] = real_mem
        write_json(real_mem, memory_root / f"task{tid}_stage2_real_memory.json")

        qgen_adapter = Path(args.qgen_adapter_root) / f"task{tid}"
        if not (qgen_adapter / "adapter_config.json").exists():
            raise FileNotFoundError(
                f"Missing qgen adapter for task{tid}: {qgen_adapter}. "
                "Train question-generation adapters before building replay data."
            )
        pseudo_mem, pool = build_pseudo_samples(args, task, skeleton_entries[tid], qgen_adapter, rng)
        stage2_pseudo_memory[tid] = pseudo_mem
        pseudo_pools[tid] = pool
        write_json(pseudo_mem, memory_root / f"task{tid}_stage2_pseudo_memory.json")
        write_json(pool, memory_root / f"task{tid}_stage2_pseudo_pool.json")

    counts_report: dict[str, Any] = {
        "source_data_root": str(source),
        "replay_data_root": str(out),
        "memory_root": str(memory_root),
        "settings": {
            "stage1_memory_size": args.stage1_memory_size,
            "stage2_memory_size": args.stage2_memory_size,
            "real_memory_per_task": args.real_memory_per_task,
            "pseudo_per_task": args.pseudo_per_task,
            "pseudo_pool_size": args.pseudo_pool_size,
            "embedding_model": args.embedding_model,
            "qgen_base_model": args.qgen_base_model,
            "qgen_adapter_root": args.qgen_adapter_root,
            "structure_synthesis": args.structure_synthesis,
            "structure_base_model": args.structure_base_model or args.qgen_base_model,
            "structure_sample_size": args.structure_sample_size,
        },
        "tasks": {},
    }

    # Upstream train1 files already include schema replay for later tasks. When
    # that is detected, keep train1 unchanged; otherwise append selected schema
    # memories so freshly prepared single-task data still works.
    source_train1_has_replay = {}
    for task in TASKS:
        tid = task["id"]
        train1 = read_json(source / task["folder"] / task["train1"])
        source_train1_has_replay[tid] = any(
            sample.get("task_name") not in ("", task["name"]) for sample in train1
        )

    for task in TASKS:
        tid = task["id"]
        task_dir = out / task["folder"]
        current_train1 = read_json(source / task["folder"] / task["train1"])
        current_train2 = read_json(source / task["folder"] / task["train2"])
        prev_ids = list(range(1, tid))

        replay_train1 = list(current_train1)
        replay_train2 = list(current_train2)
        if not source_train1_has_replay[tid]:
            for prev_id in prev_ids:
                replay_train1.extend(stage1_memory[prev_id])
        for prev_id in prev_ids:
            replay_train2.extend(stage2_real_memory[prev_id])
            replay_train2.extend(stage2_pseudo_memory[prev_id])

        write_json(replay_train1, task_dir / task["train1"])
        write_json(replay_train2, task_dir / task["train2"])
        counts_report["tasks"][f"task{tid}"] = {
            "task_name": task["name"],
            "stage1_train_samples": len(replay_train1),
            "stage1_current_samples": len(current_train1),
            "stage1_replay_samples": len(replay_train1) - len(current_train1),
            "stage1_source_already_had_replay": source_train1_has_replay[tid],
            "stage2_train_samples": len(replay_train2),
            "stage2_current_samples": len(current_train2),
            "stage2_replay_samples": len(replay_train2) - len(current_train2),
            "replayed_previous_tasks": prev_ids,
        }

    patch_split_scripts(out, args.method_name, args.save_root)
    write_json(counts_report, memory_root / "replay_data_report.json")
    write_quality_markdown(memory_root, counts_report, pseudo_pools, stage2_pseudo_memory)
    print(f"\nReplay-enabled data written to {out}")
    print(f"Memory and quality reports written to {memory_root}")


def write_quality_markdown(
    memory_root: Path,
    counts_report: dict[str, Any],
    pseudo_pools: dict[int, list[dict[str, Any]]],
    stage2_pseudo_memory: dict[int, list[dict[str, Any]]],
) -> None:
    lines = [
        "# K-DeCore Replay Data Quality Report",
        "",
        "## Data Counts",
        "",
        "| Task | Stage1 Train | Stage1 Replay | Stage2 Train | Stage2 Replay |",
        "|---|---:|---:|---:|---:|",
    ]
    for key, value in counts_report["tasks"].items():
        lines.append(
            f"| {key} ({value['task_name']}) | {value['stage1_train_samples']} | "
            f"{value['stage1_replay_samples']} | {value['stage2_train_samples']} | "
            f"{value['stage2_replay_samples']} |"
        )
    lines.extend(["", "## Pseudo Sample Selection", ""])
    for tid in sorted(pseudo_pools):
        pool = pseudo_pools[tid]
        selected = stage2_pseudo_memory[tid]
        valid_questions = sum(1 for item in pool if item.get("question_quality", {}).get("ok"))
        valid_sparql = sum(1 for item in pool if item.get("sparql_validation", {}).get("ok"))
        non_empty_sparql = sum(
            1
            for item in pool
            if (item.get("sparql_validation", {}).get("bindings") or 0) > 0
        )
        lines.extend(
            [
                f"### task{tid}",
                "",
                f"- generated pool: {len(pool)}",
                f"- valid questions: {valid_questions}",
                f"- valid SPARQL/query checks: {valid_sparql}",
                f"- non-empty SPARQL results: {non_empty_sparql}",
                f"- selected pseudo samples: {len(selected)}",
                "",
            ]
        )
        for item in selected:
            task_id = int(item.get("source_task_id", tid))
            _, question = extract_stage2_schema_question(task_id, item.get("instruction", ""))
            question = question.replace("\n", " ")
            query = str(item.get("output", "")).replace("\n", " ")
            lines.extend(
                [
                    f"- question: {question[:240]}",
                    f"  query: `{query[:240]}`",
                    "",
                ]
            )
    write_text("\n".join(lines) + "\n", memory_root / "quality_report.md")


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return parsed


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    qgen = sub.add_parser("prepare-qgen", help="build reverse query-to-question training data")
    qgen.add_argument("--source-data-root", required=True)
    qgen.add_argument("--qgen-data-root", required=True)
    qgen.add_argument("--force", action="store_true")
    qgen.set_defaults(func=prepare_qgen)

    replay = sub.add_parser("build-replay", help="select memories, synthesize pseudo samples, and build replay data")
    replay.add_argument("--source-data-root", required=True)
    replay.add_argument("--replay-data-root", required=True)
    replay.add_argument("--memory-root", required=True)
    replay.add_argument("--embedding-model", required=True)
    replay.add_argument("--qgen-base-model", required=True)
    replay.add_argument("--qgen-adapter-root", required=True)
    replay.add_argument("--method-name", default="full_kdecore_replay")
    replay.add_argument("--save-root", default=None, help="absolute K-DeCore LoRA save root for split-test scripts")
    replay.add_argument("--stage1-memory-size", type=positive_int, default=5)
    replay.add_argument("--stage2-memory-size", type=positive_int, default=5)
    replay.add_argument("--real-memory-per-task", type=positive_int, default=4)
    replay.add_argument("--pseudo-per-task", type=positive_int, default=1)
    replay.add_argument("--pseudo-pool-size", type=positive_int, default=20)
    replay.add_argument("--structure-synthesis", choices=["llm", "swap"], default="llm")
    replay.add_argument("--structure-base-model", default=None)
    replay.add_argument("--structure-sample-size", type=positive_int, default=5)
    replay.add_argument("--structure-max-attempts", type=positive_int, default=80)
    replay.add_argument("--seed", type=int, default=3407)
    replay.add_argument("--sparql-endpoint", default=None)
    replay.add_argument("--validate-sparql", action="store_true")
    replay.add_argument("--force", action="store_true")
    replay.set_defaults(func=build_replay)

    patch = sub.add_parser("patch-splits", help="point generated split-test scripts at a run save root")
    patch.add_argument("--data-root", required=True)
    patch.add_argument("--method-name", default="full_kdecore_replay")
    patch.add_argument("--save-root", default=None)
    patch.set_defaults(func=patch_splits)
    return parser


def main() -> None:
    parser = make_parser()
    args = parser.parse_args()
    if getattr(args, "command", None) == "build-replay":
        expected = args.real_memory_per_task + args.pseudo_per_task
        if expected != args.stage2_memory_size:
            raise ValueError(
                f"real_memory_per_task + pseudo_per_task must equal stage2_memory_size; "
                f"got {args.real_memory_per_task} + {args.pseudo_per_task} != {args.stage2_memory_size}"
            )
    args.func(args)


if __name__ == "__main__":
    main()

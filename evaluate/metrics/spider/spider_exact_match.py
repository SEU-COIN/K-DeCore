"""Spider exact match metric.

The official Spider evaluator usually builds schemas from sqlite database files.
K-DeCore test examples also serialize table metadata, so exact-match evaluation
can still run when sqlite files are unavailable.
"""

import os
from typing import Any, Dict

from third_party.spider import evaluation as spider_evaluation
from third_party.spider.process_sql import Schema


def _schema_from_reference(reference: Dict[str, Any]) -> Schema:
    """Build a Spider Schema from serialized table metadata."""
    tables = reference["db_table_names"]
    table_ids = reference["db_column_names"]["table_id"]
    column_names = reference["db_column_names"]["column_name"]
    schema = {table.lower(): [] for table in tables}
    for table_id, column_name in zip(table_ids, column_names):
        if table_id < 0:
            continue
        schema[tables[table_id].lower()].append(str(column_name).lower())
    return Schema(schema)


def compute_exact_match_metric(predictions, references) -> Dict[str, Any]:
    foreign_key_maps = dict()
    reference_by_db = dict()
    for reference in references:
        db_id = reference["db_id"]
        reference_by_db.setdefault(db_id, reference)
        if db_id not in foreign_key_maps:
            foreign_key_maps[db_id] = spider_evaluation.build_foreign_key_map(
                {
                    "table_names_original": reference["db_table_names"],
                    "column_names_original": list(
                        zip(
                            reference["db_column_names"]["table_id"],
                            reference["db_column_names"]["column_name"],
                        )
                    ),
                    "foreign_keys": list(
                        zip(
                            reference["db_foreign_keys"]["column_id"],
                            reference["db_foreign_keys"]["other_column_id"],
                        )
                    ),
                }
            )

    evaluator = spider_evaluation.Evaluator.__new__(spider_evaluation.Evaluator)
    evaluator.db_dir = references[0]["db_path"]
    evaluator.kmaps = foreign_key_maps
    evaluator.etype = "match"
    evaluator.db_paths = {}
    evaluator.schemas = {}
    for db_id in foreign_key_maps:
        db_path = os.path.join(evaluator.db_dir, db_id, db_id + ".sqlite")
        evaluator.db_paths[db_id] = db_path
        if os.path.exists(db_path):
            evaluator.schemas[db_id] = Schema(spider_evaluation.get_schema(db_path))
        else:
            evaluator.schemas[db_id] = _schema_from_reference(reference_by_db[db_id])
    evaluator.scores = {
        level: {
            "count": 0,
            "partial": {
                type_: {
                    "acc": 0.0,
                    "rec": 0.0,
                    "f1": 0.0,
                    "acc_count": 0,
                    "rec_count": 0,
                }
                for type_ in spider_evaluation.PARTIAL_TYPES
            },
            "exact": 0.0,
            "exec": 0,
        }
        for level in spider_evaluation.LEVELS
    }

    for prediction, reference in zip(predictions, references):
        turn_idx = reference.get("turn_idx", 0)
        # skip final utterance-query pairs
        if turn_idx < 0:
            continue
        _ = evaluator.evaluate_one(reference["db_id"], reference["query"], prediction)
    evaluator.finalize()
    return {
        "exact_match": evaluator.scores["all"]["exact"],
    }

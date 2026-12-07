"""Trích xuất văn bản quy chế và tạo dữ liệu cho hai chiến lược phân đoạn."""

import argparse
from pathlib import Path

from src.common.config import project_root, load_yaml
from src.common.jsonl import write_jsonl
from src.ingestion.chunking import chunk_documents
from src.ingestion.documents import load_documents


def main() -> None:
    root = project_root()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=root / "data" / "raw")
    parser.add_argument("--manifest", type=Path, default=root / "data" / "raw" / "manifest.csv")
    parser.add_argument("--config", type=Path, default=root / "configs" / "chunking.yaml")
    parser.add_argument("--output-dir", type=Path, default=root / "data" / "processed")
    args = parser.parse_args()

    config = load_yaml(args.config)["strategies"]
    documents = load_documents(args.raw_dir, args.manifest)
    if not documents:
        raise SystemExit(f"Chưa có PDF, DOCX hoặc TXT trong {args.raw_dir}")

    for strategy_name, strategy_config in config.items():
        if strategy_name == "fixed_overlap":
            chunks = chunk_documents(
                documents,
                strategy_name,
                fixed_size=int(strategy_config["chunk_size_chars"]),
                overlap=int(strategy_config["overlap_chars"]),
            )
        elif strategy_name == "legal_hierarchical":
            chunks = chunk_documents(
                documents,
                strategy_name,
                max_chars=int(strategy_config["max_chunk_chars"]),
            )
        else:
            raise ValueError(f"Chưa có bộ phân đoạn cho chiến lược {strategy_name}")
        destination = args.output_dir / strategy_config["output_file"]
        write_jsonl(destination, (chunk.to_dict() for chunk in chunks))
        print(f"{strategy_name}: {len(chunks)} đoạn -> {destination}")


if __name__ == "__main__":
    main()

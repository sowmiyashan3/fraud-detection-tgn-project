"""Command line for the fraud detection project. Run `python main.py --help`."""
import argparse
from pathlib import Path

from src.config import (
    OUTPUT_DIR, RAW_DATA_DIR, SAMPLE_DATA_DIR, DataConfig, ModelConfig, TrainConfig,
)


def sample_data(args) -> None:
    from src.data.sample import generate_sample_data

    print(f"Wrote synthetic sample data to {generate_sample_data(SAMPLE_DATA_DIR)}")


def train(args) -> None:
    from src.data.pipeline import prepare_dataset
    from src.training.trainer import train as run_training

    data_cfg = DataConfig(data_dir=str(Path(args.data_dir).resolve()),
                          sample_frac=args.sample_frac, max_rows=args.max_rows)
    train_cfg = TrainConfig(epochs=args.epochs, batch_size=args.batch_size, lr=args.lr)
    run_training(prepare_dataset(data_cfg), data_cfg, ModelConfig(), train_cfg, args.output_dir,
                 trees_only=args.trees_only)


def evaluate(args) -> None:
    from src.training.trainer import evaluate as run_evaluation, load_trained_dataset

    run_evaluation(load_trained_dataset(args.output_dir)[0], args.output_dir)


def export_graph(args) -> None:
    from src.graph.neo4j_store import FraudGraphStore
    from src.training.trainer import load_predictions, load_trained_dataset

    with FraudGraphStore.from_settings() as store:
        data, _ = load_trained_dataset(args.output_dir)
        count = store.save(data, load_predictions(args.output_dir))
    print(f"Saved {count:,} edges to Neo4j")


def explain(args) -> None:
    from src.explain.report import build_reports
    from src.training.trainer import load_predictions, load_trained_dataset

    data, cfg = load_trained_dataset(args.output_dir)
    rag = store = None
    if args.rag != "none":
        if args.rag == "langchain":
            from src.explain.rag_langchain import LangChainRAG as RAG
        else:
            from src.explain.rag_llamaindex import LlamaIndexRAG as RAG
        # One namespace per dataset, so sample cases never mix with real ones.
        rag = RAG.from_settings(data, namespace=Path(cfg.data_dir).name)
    if args.neo4j:
        from src.graph.neo4j_store import FraudGraphStore
        store = FraudGraphStore.from_settings()

    report = build_reports(data, load_predictions(args.output_dir), args.top, rag, store)
    if store is not None:
        store.driver.close()
    path = Path(args.output_dir) / "report.md"
    path.write_text(report, encoding="utf-8")
    print(f"\n{report}\nSaved to {path}")


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Temporal graph-based fraud detection")
    commands = parser.add_subparsers(dest="command", required=True)

    def command(name, handler, help_text):
        sub = commands.add_parser(name, help=help_text)
        sub.set_defaults(handler=handler)
        return sub

    command("sample-data", sample_data, "generate a small synthetic dataset")

    p = command("train", train, "train the model and evaluate it on the test period")
    p.add_argument("--data-dir", default=str(RAW_DATA_DIR))
    p.add_argument("--epochs", type=int, default=TrainConfig.epochs)
    p.add_argument("--batch-size", type=int, default=TrainConfig.batch_size)
    p.add_argument("--lr", type=float, default=TrainConfig.lr)
    p.add_argument("--sample-frac", type=float, default=DataConfig.sample_frac,
                   help="share of non-fraud training rows to keep")
    p.add_argument("--trees-only", action="store_true",
                   help="skip the graph model, which is slower and needs more memory")
    p.add_argument("--max-rows", type=int, help="use only the earliest N transactions")

    p_eval = command("evaluate", evaluate, "evaluate the saved model again")
    p_graph = command("export-graph", export_graph, "store scored transactions in Neo4j")
    p_explain = command("explain", explain, "write a report on the riskiest transactions")
    p_explain.add_argument("--top", type=int, default=3)
    p_explain.add_argument("--rag", choices=["none", "langchain", "llamaindex"], default="none",
                           help="add a Gemini analysis with similar cases from Pinecone")
    p_explain.add_argument("--neo4j", action="store_true",
                           help="add linked transactions from Neo4j (run export-graph first)")
    for sub in (p, p_eval, p_graph, p_explain):
        sub.add_argument("--output-dir", default=str(OUTPUT_DIR))
    return parser.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    args.handler(args)


if __name__ == "__main__":
    main()

from rag.retrieval.retriever import Retriever
from rag.generation.qwen_generator import QwenGenerator


QUESTIONS = [
    "How does QLoRA reduce GPU memory usage?",
    "How do you measure LLM inference performance?",
    "What is Retrieval-Augmented Generation?",
    "What optimizer should I use for training a vision transformer?",
]


def main():
    retriever = Retriever()
    generator = QwenGenerator()

    for i, question in enumerate(QUESTIONS, start=1):
        print("\n" + "=" * 80)
        print(f"QUESTION {i}")
        print("=" * 80)
        print(question)

        results = retriever.retrieve(question, top_k=2)

        print("\nRETRIEVED CONTEXT")
        print("-" * 80)

        for result in results:
            print(
                f"[{result['source']}] "
                f"score={result['score']:.4f}"
            )
            print(result["text"])
            print()

        result = generator.generate(
            question=question,
            contexts=results,
        )

        print("=" * 80)
        print("RAG ANSWER")
        print("=" * 80)
        print(result["answer"])

        print("\nMETRICS")
        print(f"Generated tokens: {result['generated_tokens']}")
        print(f"Generation time: {result['generation_time_seconds']:.2f}s")
        print(f"Tokens/sec: {result['tokens_per_second']:.2f}")
        print(f"Peak VRAM: {result['peak_vram_gb']:.2f} GB")


if __name__ == "__main__":
    main()

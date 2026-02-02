from pipeline import AIPipeline

def main():
    # Initialize AI pipeline
    pipeline = AIPipeline()

    print("\n Welcome to AI Customer Intelligence Pipeline!")
    print("Type 'exit' to quit.\n")

    while True:
        # 1️⃣ User query
        query = input("\n Ask something: ")
        if query.lower() == "exit":
            print(" Exiting AI Pipeline. Goodbye!")
            break

        # 2️⃣ Extra input only for sentiment analysis
        extra_input = None
        if "sentiment" in query.lower():
            extra_input = input(" Extra input (review text): ")

        # 3️⃣ Run AI pipeline
        output = pipeline.run(query, extra_input)

        # 4️⃣ Print results
        print("\n AI Response:")
        for k, v in output.items():
            print(f"{k}: {v}")

if __name__ == "__main__":
    main()

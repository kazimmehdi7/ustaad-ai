# Roadmap

This page explains each step of the project in more detail, including what will be built and how we will know that the step is finished.

## Step 1 · Baseline test (E1) — done

We loaded the untrained Qwen2.5-0.5B-Instruct model and asked it 12 sample questions in English, Urdu and Roman Urdu. The English answers were sensible, but all five Urdu answers were broken, which confirms the problem the project sets out to solve.

**Finished when:** the answers and timings are saved and summarised in the README.

## Step 2 · Test set

We will choose four or five explanation-heavy chapters of the 9th class Biology textbook, such as cell structure, bioenergetics, nutrition and transport. From these chapters we will write about 200 questions, with 100 in English and 100 in Urdu. Each question will store its reference answer and the textbook page and chunk where the answer can be found, so that retrieval can be scored later.

**Finished when:** every question has been checked by hand, and the file is saved in `data/questions/`.

## Step 3 · Retrieval-augmented generation (E3)

We will extract the textbook text page by page, split it into chunks of about 300 words with a small overlap, turn each chunk into an embedding with BGE-M3, and store the embeddings in a FAISS index. For each question, the three closest chunks are added to the prompt before the model answers.

**Finished when:** E3 answers are saved, and retrieval recall@3 is measured separately for English and Urdu.

## Step 4 · Fine-tuning (E2 and E4)

We will filter public Urdu instruction data down to about 5,000 to 10,000 good examples and train a LoRA adapter on top of the base model on a free T4 GPU. The base model stays frozen, and only the small adapter is trained.

**Finished when:** the training loss has gone down and levelled off, the adapter is saved, and E2 and E4 answers are saved.

## Step 5 · Evaluation

We will score every answer from E1 to E4, and from a large reference model, for correctness and faithfulness using a large language model as a judge. We will then check about 30 answers by hand to confirm that the judge's scores agree with a human reviewer.

**Finished when:** the full results table is published in the README, together with a short explanation of what fine-tuning and retrieval each added.

## Step 6 · Demo app

We will build a Gradio chat app where a student can ask a question in English or Urdu and see both the answer and the textbook page it came from. The app will be deployed on Hugging Face Spaces, so that anyone can try it from a link.

**Finished when:** the live demo link works and is added to the README.

## Step 7 · Release and report

We will publish the LoRA adapter on Hugging Face with a model card, write the final report, and record a short demo video.

**Finished when:** the adapter, the report and the video are all linked from the README.

# Ustaad AI

**A bilingual English–Urdu study assistant for 9th class Biology, built with a fine-tuned small language model and retrieval-augmented generation (RAG).**

*Ustaad* means *teacher* in Urdu. This project tests whether a small, free AI model can become a useful Biology tutor for Pakistani students when it is fine-tuned for Urdu and connected to the school textbook.

![Status](https://img.shields.io/badge/status-in%20progress-orange)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![Model](https://img.shields.io/badge/model-Qwen2.5--0.5B--Instruct-purple)
![License](https://img.shields.io/badge/license-MIT-green)

---

## Table of contents

- [The problem](#the-problem)
- [The solution](#the-solution)
- [How it works](#how-it-works)
- [Experiments](#experiments)
- [Results so far](#results-so-far)
- [Tech stack](#tech-stack)
- [Data](#data)
- [Project structure](#project-structure)
- [Getting started](#getting-started)
- [Roadmap](#roadmap)
- [Limitations](#limitations)
- [Author](#author)
- [Acknowledgements](#acknowledgements)
- [License](#license)

---

## The problem

Many students in Pakistan think in Urdu, but they study science from English textbooks. When they get stuck, they often turn to AI chatbots, and this creates three problems.

1. **Big AI models are paid and need the internet.** Tools like ChatGPT and Gemini can answer school questions well, but they are expensive to use for millions of students, and they need a stable internet connection.
2. **Small free models are weak in Urdu.** Open models that anyone can run for free usually write fluent English but give broken answers in Urdu. Our own baseline test, shown below, confirms this, and it also shows that their English answers can contain confident factual mistakes.
3. **No chatbot follows the textbook.** A general chatbot answers from its own memory, so its answer may not match what the student's textbook says, and the student cannot see where the answer came from.

A student might ask the same question in three different ways, and a good assistant should understand all of them:

| Language | Example question |
|---|---|
| English | What is photosynthesis? |
| Urdu | ضیائی تالیف کیا ہے؟ |
| Roman Urdu | Paudey apni khuraak kaise banate hain? |

## The solution

Ustaad AI combines two techniques so that a small model can give correct, textbook-based answers in both English and Urdu.

- **Fine-tuning with LoRA** teaches the model *how* to answer. We train a small add-on on Urdu question-and-answer data, so the model learns to reply in clear Urdu and in a teaching style.
- **Retrieval-augmented generation (RAG)** gives the model *what* to answer. Before the model replies, the system searches the textbook, finds the most relevant paragraphs, and adds them to the question. This works like an open-book exam, because the model reads the right page instead of relying on memory.

The project then measures how much each technique helps on its own and how much they help together.

**Research question:** To what extent do parameter-efficient fine-tuning, retrieval-augmented generation, and their combination improve the accuracy and bilingual quality of a small language model's answers to 9th class Biology questions?

## How it works

The system has three stages. Stages A and B are done once, before anyone uses the system, and Stage C runs every time a student asks a question.

```mermaid
flowchart TB
    subgraph A["Stage A · Fine-tuning (done once)"]
        direction LR
        A1[Urdu Q&A data<br/>5–10k examples] --> A2[LoRA training<br/>on a free GPU] --> A3[Qwen2.5-0.5B<br/>+ LoRA adapter]
    end
    subgraph B["Stage B · Indexing the textbook (done once)"]
        direction LR
        B1[Biology textbook PDF] --> B2[Split into<br/>paragraph chunks] --> B3[BGE-M3<br/>embeddings] --> B4[(FAISS<br/>vector index)]
    end
    subgraph C["Stage C · Answering a question (every time)"]
        direction LR
        C1[Student question<br/>English or Urdu] --> C2[Retrieve the<br/>top 3 chunks] --> C3[Question +<br/>textbook text] --> C4[Fine-tuned model<br/>writes the answer] --> C5[Answer +<br/>textbook page]
    end
    A --> B --> C
```

- **Stage A, fine-tuning.** We take Urdu instruction data and train a LoRA adapter on top of Qwen2.5-0.5B-Instruct. LoRA keeps the original model frozen and trains only a small number of extra weights, which makes training fast enough for a free cloud GPU.
- **Stage B, indexing.** We split the textbook into chunks of about one paragraph each. The BGE-M3 model turns every chunk into an embedding, which is a list of numbers that represents its meaning, and FAISS stores these embeddings for fast search. Because BGE-M3 is multilingual, an Urdu question can still find an English paragraph.
- **Stage C, answering.** The student's question is turned into an embedding, FAISS finds the three closest textbook chunks, and the fine-tuned model writes an answer using those chunks. The app shows the textbook page next to the answer, so the student can check it.

## Experiments

We test four versions of the system on the same set of about 200 questions, so that the only thing that changes between them is the part being tested. We also compare against a large commercial model to see how close a small free model can get.

| Version | Model | Textbook search (RAG) | What it tells us |
|---|---|---|---|
| **E1** | Base Qwen2.5-0.5B | No | The starting point, also called the baseline |
| **E2** | Fine-tuned (LoRA) | No | How much fine-tuning helps on its own |
| **E3** | Base Qwen2.5-0.5B | Yes | How much the textbook helps on its own |
| **E4** | Fine-tuned (LoRA) | Yes | The full system, which we expect to perform best |
| Reference | ChatGPT or Gemini | No | How close a small free model gets to a large paid one |

**What we measure**

| Metric | What it checks |
|---|---|
| Answer correctness | Whether the answer is right according to the textbook, reported separately for English and Urdu |
| Faithfulness | Whether the answer only states things that the retrieved textbook text supports |
| Retrieval recall@3 | How often the correct textbook paragraph is among the top three search results |
| Latency | How many seconds the system takes to produce one answer |
| Urdu fluency | A manual rating from 1 to 5 of how natural the Urdu sounds, on a sample of answers |

Correctness and faithfulness are scored by a large language model acting as a judge, and we check a sample of about 30 answers by hand to make sure the judge agrees with a human reviewer.

## Results so far

### E1 · Baseline (completed on 18 December 2026)

We asked the untrained Qwen2.5-0.5B-Instruct model 12 sample Biology questions on a free NVIDIA T4 GPU in Google Colab. The notebook for this run is [`notebooks/01_baseline_E1.ipynb`](notebooks/01_baseline_E1.ipynb), and every answer is saved in [`results/e1_baseline.json`](results/e1_baseline.json) (also available as a [CSV file](results/e1_baseline.csv)).

| Language | Questions | Average time per answer | What we observed |
|---|---|---|---|
| English | 5 | 3.3 seconds | All five answers were fluent and on topic, but three of them contained factual errors. |
| Urdu | 5 | 11.0 seconds | All five answers were meaningless. Four of them got stuck repeating the same phrase until they hit the length limit, and one even switched into Persian. |
| Roman Urdu | 2 | 1.2 seconds | One question was answered in English instead of Roman Urdu, and the other ("Dil ka kya kaam hai?", which means "What does the heart do?") was refused with "I'm sorry, but I can't assist with that." |

**Examples of the English errors.** These show why the model needs the textbook, and not only better language skills:

- When asked about photosynthesis, the model said that it *"releases carbon dioxide from the atmosphere, contributing to the cycle of air pollution"*, which is wrong, because photosynthesis takes in carbon dioxide and releases oxygen.
- When asked how plant and animal cells differ, the model said that *"an animal cell has two nuclei"*, which is wrong, because animal cells normally have one nucleus.
- When asked about mitochondria, the model said that they use oxygen *"to split water molecules"*, which is wrong, because splitting water happens in photosynthesis, while mitochondria use oxygen to make water.

**What this shows:** the small model is weak in two different ways. In Urdu it cannot form meaningful sentences at all, which is the problem that fine-tuning (E2) is meant to fix. In English it sounds confident but sometimes states wrong facts, which is the problem that retrieval from the textbook (E3) is meant to fix. Urdu answers were also more than three times slower than English answers, because Urdu text is split into many more tokens and because the broken answers kept repeating until they reached the length limit. These results are the "before" point that E2, E3 and E4 will be compared against.

### E2, E3 and E4

These experiments are in progress, and their results will be added here as each one is completed.

## Tech stack

| Part | Tool | Why we use it |
|---|---|---|
| Language model | [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) | It is small, free and instruction-tuned, so it can be trained and run on a free GPU. |
| Fine-tuning | LoRA and QLoRA with Hugging Face PEFT and TRL | It trains only a small add-on, which makes training fast and cheap. |
| Embeddings | [BAAI/bge-m3](https://huggingface.co/BAAI/bge-m3) | It is multilingual, so it can match Urdu questions with English or Urdu text. |
| Vector search | FAISS | It finds the most similar textbook chunks in milliseconds, even on a CPU. |
| OCR (text recognition) | Tesseract, pypdfium2 and pytesseract | The textbook is a scanned PDF with no text layer, so we read every page with OCR after removing the light-grey watermark from the image. |
| PDF reading | pypdf | It extracts text from PDFs that already have a text layer. |
| Interface | Gradio | It builds a simple chat website for the live demo. |
| Compute | Google Colab and Kaggle (free tiers) | They provide a free 16 GB GPU, so the whole project costs nothing to run. |

## Data

The project uses three separate sets of data, and each one has a different job.

1. **Fine-tuning data.** We use public Urdu instruction datasets from Hugging Face, such as [urdu-instruct](https://huggingface.co/datasets/large-traversaal/urdu-instruct) and Urdu Alpaca ([saillab/alpaca_urdu_taco](https://huggingface.co/datasets/saillab/alpaca_urdu_taco), licensed CC BY-NC for academic and research use). We filter them down to about 5,000 to 10,000 good question-and-answer examples, because some of the data is machine-translated.
2. **Knowledge base.** We use selected chapters of the 9th class Biology textbook (2026 edition, Single National Curriculum) published by the Punjab Curriculum and Textbook Board (PCTB). The copy we use is a scanned PDF, so its text is read with our OCR tool, described below. Neither the textbook nor its extracted text is stored in this repository, because the copyright belongs to PCTB.
3. **Test set.** The test set, [`data/questions/test_set_v1.json`](data/questions/test_set_v1.json), has 200 questions from five chapters of the textbook: The Cell (3), Biomolecules (6), Enzymes (7), Bioenergetics (8) and Plant Physiology (9). There are 100 questions in English, and each one has an Urdu version with the same meaning, so that English and Urdu are tested on exactly the same content and any difference in scores comes from the language alone. Every question records a reference answer, the page of the book where the answer can be found, and its type (definition, function, process, comparison, reason or fact). The test questions are never used for training. Every reference answer was checked against the book, and wherever the OCR text was unclear it was checked against the scanned page itself, which corrected one answer that the OCR had cut short.

### Reading a scanned textbook with OCR

Many Pakistani textbooks are shared online as scanned PDFs, which are photos of the printed pages with no text that a computer can search. Our OCR tool, [`src/ustaad/ocr.py`](src/ustaad/ocr.py), turns such a PDF into searchable text in four steps:

1. **Render** each page as a 300 DPI greyscale image.
2. **Clean the image** by smoothing it and turning every light-grey pixel white. The book is printed in dark ink while the website watermark on the scan is light grey, so this removes most of the watermark before the text is read.
3. **Recognise** the text with Tesseract.
4. **Clean the text** by dropping leftover watermark lines and stray symbols, and by detecting the page number printed at the bottom of the page.

The result is one record per page, saved as a JSON Lines file, which the RAG step later splits into chunks:

```json
{"pdf_page": 9, "printed_page": 10, "text": "1.3 Careers in Biology ...", "words": 233}
```

On the 174-page Biology textbook, the tool read every page in under two minutes on a two-core machine, and it flagged the only two pages with very little text (the cover and a full-page picture) so they could be checked by hand. If a run is stopped part of the way through, starting it again continues from the last saved page.

```bash
python scripts/ocr_textbook.py --pdf data/textbook/biology9.pdf --out data/textbook/biology9_pages.jsonl
```

## Project structure

```
ustaad-ai/
├── README.md                     Project overview (this file)
├── LICENSE                       MIT license
├── requirements.txt              Python libraries the project needs
├── notebooks/
│   ├── 01_baseline_E1.ipynb      Step 1: baseline test of the untrained model
│   └── 02_rag_E3.ipynb           Step 3: builds the textbook search, measures recall@k, and runs E1 and E3 on the test set
├── src/ustaad/
│   ├── __init__.py
│   ├── config.py                 Model name, prompt and generation settings
│   ├── generate.py               Loads the model and answers questions
│   ├── rag.py                    Splits the textbook into chunks, builds the BGE-M3 + FAISS index, and measures recall@k
│   └── ocr.py                    Reads scanned PDF textbooks with OCR
├── scripts/
│   ├── run_baseline.py           Runs the baseline on a question file from the command line
│   └── ocr_textbook.py           Turns a scanned textbook PDF into text, one record per page
├── data/
│   └── questions/
│       ├── sample_questions.json 12 sample questions in English, Urdu and Roman Urdu
│       └── test_set_v1.json      200 test questions (100 English, 100 Urdu) with reference answers and book pages
├── results/                      Saved answers and scores from each experiment
└── docs/
    └── roadmap.md                Detailed plan for the remaining steps
```

New folders for retrieval, training and evaluation will be added as each step of the roadmap is completed.

## Getting started

### Option 1: run the notebook (easiest)

1. Open [`notebooks/01_baseline_E1.ipynb`](notebooks/01_baseline_E1.ipynb) in Google Colab or Kaggle.
2. Turn on a GPU: in Colab, go to **Runtime → Change runtime type → T4 GPU**, and in Kaggle, set **Accelerator → GPU T4** and **Internet → On**.
3. Click **Run all**. The first run downloads the model, which is about 1 GB, so it takes a few minutes.

### Option 2: run it locally or on a server

You need Python 3.10 or newer, and a GPU is recommended, although the 0.5B model can also run slowly on a CPU.

```bash
git clone https://github.com/kazimmehdi7/ustaad-ai.git
cd ustaad-ai
pip install -r requirements.txt
python scripts/run_baseline.py --questions data/questions/sample_questions.json --out results/e1_baseline.json
```

The script asks every question in the file, prints each answer, and saves all the answers with their timings to the output file.

## Roadmap

- [x] Project proposal presented (11 December 2026)
- [x] **Step 1:** baseline test of the untrained model (E1), with all answers saved in `results/`
- [x] **Step 2a:** read the scanned textbook with OCR (all 174 pages)
- [x] **Step 2b:** write the test set of 200 questions from five textbook chapters, and check every answer against the book
- [ ] **Step 3:** build the RAG pipeline with BGE-M3 and FAISS, and run E3 (the code and notebook are ready, and the results will be added after the run)
- [ ] **Step 4:** fine-tune the model with LoRA, and run E2 and E4
- [ ] **Step 5:** evaluate all versions, check the judge by hand, and publish the results table
- [ ] **Step 6:** build the Gradio chat app and deploy a live demo on Hugging Face Spaces
- [ ] **Step 7:** publish the LoRA adapter on Hugging Face and write the final report

More detail on each step is in [`docs/roadmap.md`](docs/roadmap.md).

## Limitations

We want to be clear about what this project does and does not cover.

- It covers only four or five chapters of one subject, so it is not a full tutor yet.
- A 0.5B-parameter model will still make mistakes, especially with long or tricky questions.
- RAG reduces wrong answers but does not remove them completely, which is why we measure faithfulness.
- Roman Urdu is spelled in many different ways, so we test it as an extra rather than as a main goal.
- Part of the test set is drafted with the help of a large language model, although every question is checked and corrected by hand.

## Author

**Kazim Mehdi** (Syed Muhammad Kazim Mehdi)

This project is designed, built and maintained by Kazim Mehdi as a Deep Learning course project at COMSATS University Islamabad, and as a portfolio project in applied AI and large language models.

- GitHub: [@kazimmehdi7](https://github.com/kazimmehdi7)

## Acknowledgements

- **Dr Muhammad Dilshad Sabir**, Deep Learning course instructor at COMSATS University Islamabad, for guidance on the project.
- The **Qwen team** for releasing the Qwen2.5 models openly.
- The **Beijing Academy of Artificial Intelligence (BAAI)** for the BGE-M3 embedding model.
- The creators of the Urdu instruction datasets used for fine-tuning.
- The **Punjab Curriculum and Textbook Board** for the Biology textbook used as the knowledge base.

## License

The code in this repository is released under the [MIT License](LICENSE), copyright © 2026 Kazim Mehdi. Datasets, models and textbooks used by this project keep their own licenses, and the textbook content remains the property of the Punjab Curriculum and Textbook Board.

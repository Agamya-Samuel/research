# Large language models — origin and research map

**Snapshot date:** 2026-12-30
**Question:** Where did LLMs come from, and what are the foundational + current papers covering LLMs and adjacent technologies?
**Scope:** Papers, technical reports, surveys, and a few canonical articles. Links checked via Exa and Firecrawl on 2026-12-30. Not every item was re-verified individually; arXiv/DOI links are canonical forms.
**Type:** Literature map / reading list

## Bottom line

- The direct lineage is: **n-gram LMs → neural probabilistic LM (Bengio 2003) + word embeddings (word2vec 2013) → RNN/LSTM seq2seq and attention (2014–2015) → Transformer (2017) → GPT / BERT (2018) → GPT-2 (2019) / GPT-3 (2020) → scaling laws (2020) and Chinchilla (2022) → RLHF/InstructGPT (2022) → GPT-4, LLaMA, and the open-model wave (2023–).**
- "LLM" is a scaling-era label. The term "large language model" is already attested in 2007 machine-translation work; it became the community term after GPT-3-scale models showed in-context/few-shot behavior (Zhao et al., 2023, §1).
- The research area now has four pillars: **architecture**, **pre-training data + scaling**, **post-training/alignment**, and **systems/efficiency**, plus **applications/agents** and **evaluation/safety**.
- Reading order for a fast grounding: Attention (2017) → GPT (2018) → BERT (2018) → GPT-3 (2020) → Scaling Laws (2020) → Chinchilla (2022) → InstructGPT (2022) → Chain-of-Thought (2022) → LoRA (2021) → RAG (2020) → LLaMA (2023) → GPT-4 (2023) → DPO (2023) → A Survey of Large Language Models (2023).

**Canonical index:** [`references.csv`](references.csv) — 89 papers with `stream,title,authors_venue_year,year,url,relevance`. The tables below mirror it in prose form.

## Keywords and search terms used

**Core / origin**
- `large language model origin history survey`
- `Attention Is All You Need transformer arXiv`
- `GPT-1 Improving Language Understanding by Generative Pre-Training`
- `BERT Pre-training of Deep Bidirectional Transformers`
- `GPT-2 Language Models are Unsupervised Multitask Learners`
- `GPT-3 Language Models are Few-Shot Learners`
- `neural probabilistic language model Bengio 2003`
- `word2vec distributed representations of words`
- `LSTM Hochreiter Schmidhuber`, `sequence to sequence learning Sutskever`, `neural machine translation attention Bahdanau`

**Scaling and training**
- `scaling laws for neural language models Kaplan`
- `Chinchilla Training Compute-Optimal Large Language Models`
- `Gopher Scaling Language Models`, `PaLM Scaling Language Modeling with Pathways`
- `emergent abilities of large language models`
- `pretraining corpus CommonCrawl C4 C4 dataset`, `data quality filtering LLM pretraining`

**Post-training / alignment**
- `RLHF human feedback language model`
- `InstructGPT training language models to follow instructions with human feedback`
- `instruction tuning FLAN`
- `chain-of-thought prompting`, `self-consistency`, `tree of thoughts`, `ReAct`
- `Direct Preference Optimization DPO`, `Constitutional AI`, `RLAIF`

**Architecture / efficiency**
- `mixture of experts sparse gating Switch Transformer`
- `FlashAttention IO-aware exact attention`
- `LoRA low-rank adaptation`, `QLoRA`, `GPTQ`, `LLM.int8`
- `Mamba selective state spaces linear-time sequence model`
- `grouped-query attention`, `sliding window attention`, `multi-head latent attention`

**Applications / retrieval / multimodal**
- `retrieval-augmented generation RAG`
- `tool use Toolformer`, `LLM agents survey`
- `multimodal large language models MM-LLMs`
- `CLIP`, `ViT`, `Flamingo`, `LLaVA`, `Whisper`

**Models / reports**
- `LLaMA open and efficient foundation language models`
- `GPT-4 Technical Report`, `Llama 2`, `Llama 3 herd of models`
- `Mistral 7B`, `Qwen technical report`, `DeepSeek-V3 technical report`, `DeepSeek-R1`
- `Gemini technical report`

**Evaluation / critique**
- `MMLU massive multitask language understanding`
- `BIG-bench`, `HELM`, `TruthfulQA`, `GSM8K`, `HumanEval`
- `stochastic parrots`, `Climbing towards NLU`
- `origins of generative AI transcription machine translation`

**Search syntax that worked:** exact paper titles in quotes; `arXiv` + title; explicit author/year pairs; `review` / `survey` / `technical report` suffixes. Firecrawl research-paper search was best for surveys and abstracts; Exa was best for finding canonical arXiv/OpenAI/ACL pages.

## Reading map

### 0. Origin and pre-Transformer lineage

| Year | Paper | Why it matters | Link |
|---|---|---|---|
| 1997 | Hochreiter & Schmidhuber, *Long Short-Term Memory* | Gated recurrence that made sequence learning workable before attention. | [DOI](https://doi.org/10.1162/neco.1997.9.8.1735) |
| 2003 | Bengio et al., *A Neural Probabilistic Language Model* | Introduces distributed word representations learned jointly with a neural LM; direct ancestor of neural LMs. | [JMLR](https://www.jmlr.org/papers/v3/bengio03a.html) |
| 2009 | Halevy, Norvig & Pereira, *The Unreasonable Effectiveness of Data* | The "more data beats clever algorithms" thesis behind web-scale pre-training. | [DOI](https://doi.org/10.1109/MIS.2009.36) |
| 2013 | Mikolov et al., *Efficient Estimation of Word Representations in Vector Space* | word2vec (CBOW / skip-gram); makes word embeddings cheap and ubiquitous. | [arXiv:1301.3781](https://arxiv.org/abs/1301.3781) |
| 2014 | Pennington et al., *GloVe: Global Vectors for Word Representation* | Global co-occurrence embeddings; the other major pre-contextual embedding method. | [ACL](https://aclanthology.org/D14-1162/) |
| 2014 | Sutskever, Vinyals & Le, *Sequence to Sequence Learning with Neural Networks* | Encoder–decoder LSTM for translation; establishes seq2seq. | [arXiv:1409.3215](https://arxiv.org/abs/1409.3215) |
| 2014/2015 | Bahdanau, Cho & Bengio, *Neural Machine Translation by Jointly Learning to Align and Translate* | Introduces attention to relieve the fixed-vector bottleneck. | [arXiv:1409.0473](https://arxiv.org/abs/1409.0473) |
| 2016 | Sennrich et al., *Neural Machine Translation of Rare Words with Subword Units* | BPE subword tokenization; the standard tokenization idea behind modern LLM vocabularies. | [arXiv:1508.07909](https://arxiv.org/abs/1508.07909) |
| 2018 | Peters et al., *Deep contextualized word representations* (ELMo) | Context-sensitive pre-trained representations from a biLSTM; first "pre-train then fine-tune" milestone. | [arXiv:1802.05365](https://arxiv.org/abs/1802.05365) |
| 2018/2019 | Howard & Ruder, *Universal Language Model Fine-tuning for Text Classification* (ULMFiT) | Established the pre-train → fine-tune recipe for downstream NLP. | [arXiv:1801.06146](https://arxiv.org/abs/1801.06146) |

### 1. The Transformer and the first pre-trained LMs

| Year | Paper | Why it matters | Link |
|---|---|---|---|
| 2017 | Vaswani et al., *Attention Is All You Need* | The Transformer: self-attention + positional encoding, parallelizable, no recurrence. The architecture under every modern LLM. | [arXiv:1706.03762](https://arxiv.org/abs/1706.03762) |
| 2018 | Radford et al., *Improving Language Understanding by Generative Pre-Training* (GPT-1) | Decoder-only Transformer + generative pre-training + discriminative fine-tuning. | [PDF](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf) |
| 2018 | Devlin et al., *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding* | Masked LM + next-sentence prediction; encoder-only bidirectional pre-training; fine-tuning SOTA on 11 tasks. | [arXiv:1810.04805](https://arxiv.org/abs/1810.04805) |
| 2019 | Radford et al., *Language Models are Unsupervised Multitask Learners* (GPT-2) | Zero-shot multitask behavior from a 1.5B-parameter decoder-only LM; WebText data. | [PDF](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) |
| 2019 | Yang et al., *XLNet: Generalized Autoregressive Pretraining for Language Understanding* | Permutation language modeling; strong BERT alternative. | [arXiv:1906.08237](https://arxiv.org/abs/1906.08237) |
| 2019 | Liu et al., *RoBERTa: A Robustly Optimized BERT Pretraining Approach* | Shows BERT was undertrained; training recipe and data scaling matter. | [arXiv:1907.11692](https://arxiv.org/abs/1907.11692) |
| 2019 | Raffel et al., *Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer* (T5) | Text-to-text framing, C4 corpus, systematic transfer-learning study. | [arXiv:1910.10683](https://arxiv.org/abs/1910.10683) |
| 2019 | Lan et al., *ALBERT*; Clark et al., *ELECTRA*; He et al., *DeBERTa* | Encoder-model efficiency and training-objective refinements. | [ALBERT 1909.11942](https://arxiv.org/abs/1909.11942) · [ELECTRA 2003.10555](https://arxiv.org/abs/2003.10555) · [DeBERTa 2006.03654](https://arxiv.org/abs/2006.03654) |

### 2. Scale: GPT-3, scaling laws, and compute-optimal training

| Year | Paper | Why it matters | Link |
|---|---|---|---|
| 2020 | Brown et al., *Language Models are Few-Shot Learners* (GPT-3) | 175B parameters; in-context/few-shot learning without gradient updates; the "LLM era" starting point. | [arXiv:2005.14165](https://arxiv.org/abs/2005.14165) |
| 2020 | Kaplan et al., *Scaling Laws for Neural Language Models* | Power-law loss scaling with parameters, data, compute; guides compute allocation. | [arXiv:2001.08361](https://arxiv.org/abs/2001.08361) |
| 2022 | Hoffmann et al., *Training Compute-Optimal Large Language Models* (Chinchilla) | Parameters and tokens should scale roughly equally; most prior LLMs were undertrained. | [arXiv:2203.15556](https://arxiv.org/abs/2203.15556) |
| 2022 | Rae et al., *Scaling Language Models: Methods, Analysis & Insights from Training Gopher* | 280B-parameter model; data, training, evaluation detail. | [arXiv:2112.11446](https://arxiv.org/abs/2112.11446) |
| 2022 | Chowdhery et al., *PaLM: Scaling Language Modeling with Pathways* | 540B dense model on 6144 TPUs; few-shot + reasoning results. | [arXiv:2204.02311](https://arxiv.org/abs/2204.02311) |
| 2022 | Wei et al., *Emergent Abilities of Large Language Models* | Capabilities that appear abruptly with scale; frames the "emergence" debate. | [arXiv:2206.07682](https://arxiv.org/abs/2206.07682) |
| 2022 | Thoppilan et al., *LaMDA: Language Models for Dialog Applications* | Dialog-focused LLM with safety and factual grounding. | [arXiv:2201.08239](https://arxiv.org/abs/2201.08239) |
| 2024 | Ho et al., *Algorithmic Progress in Language Models* | Estimates algorithm efficiency gains roughly halving required compute every ~8 months. | [arXiv:2403.05812](https://arxiv.org/abs/2403.05812) |
| 2024 | Pearce & Song, *Reconciling Kaplan and Chinchilla Scaling Laws* | Explains the disagreement via parameter/compute definitions and scale. | [arXiv:2406.12907](https://arxiv.org/abs/2406.12907) |

### 3. Post-training, alignment, and prompting

| Year | Paper | Why it matters | Link |
|---|---|---|---|
| 2017 | Christiano et al., *Deep Reinforcement Learning from Human Preferences* | Preference-based reward learning; conceptual root of RLHF. | [arXiv:1706.03741](https://arxiv.org/abs/1706.03741) |
| 2020 | Stiennon et al., *Learning to Summarize from Human Feedback* | Applies RLHF to LM summarization; direct precursor to InstructGPT. | [arXiv:2009.01325](https://arxiv.org/abs/2009.01325) |
| 2022 | Ouyang et al., *Training Language Models to Follow Instructions with Human Feedback* (InstructGPT) | The SFT → reward model → PPO pipeline that became standard RLHF. | [arXiv:2203.02155](https://arxiv.org/abs/2203.02155) |
| 2022 | Wei et al., *Finetuned Language Models Are Zero-Shot Learners* (FLAN) | Instruction tuning on 60+ datasets improves zero-shot generalization. | [arXiv:2109.01652](https://arxiv.org/abs/2109.01652) |
| 2022 | Chung et al., *Scaling Instruction-Finetuned Language Models* (Flan-PaLM / Flan-T5) | Instruction tuning at scale; strong public models. | [arXiv:2210.11416](https://arxiv.org/abs/2210.11416) |
| 2022 | Wei et al., *Chain-of-Thought Prompting Elicits Reasoning in Large Language Models* | Intermediate reasoning steps in prompts unlock multi-step reasoning. | [arXiv:2201.11903](https://arxiv.org/abs/2201.11903) |
| 2022 | Wang et al., *Self-Consistency Improves Chain of Thought Reasoning in Language Models* | Sample multiple reasoning paths and majority-vote. | [arXiv:2203.11171](https://arxiv.org/abs/2203.11171) |
| 2023 | Yao et al., *Tree of Thoughts: Deliberate Problem Solving with Large Language Models* | Generalizes CoT to search over reasoning trees. | [arXiv:2305.10601](https://arxiv.org/abs/2305.10601) |
| 2023 | Rafailov et al., *Direct Preference Optimization: Your Language Model is Secretly a Reward Model* | Replaces RLHF's reward model + RL with a simple preference classification loss. | [arXiv:2305.18290](https://arxiv.org/abs/2305.18290) |
| 2022 | Bai et al., *Constitutional AI: Harmlessness from AI Feedback* | Self-critique + AI preference feedback (RLAIF) for harmlessness. | [arXiv:2212.08073](https://arxiv.org/abs/2212.08073) |
| 2023 | Yao et al., *ReAct: Synergizing Reasoning and Acting in Language Models* | Interleaves reasoning traces with tool/action calls; agent foundation. | [arXiv:2210.03629](https://arxiv.org/abs/2210.03629) |
| 2023 | Schick et al., *Toolformer: Language Models Can Teach Themselves to Use Tools* | Model learns when and how to call external APIs. | [arXiv:2302.04761](https://arxiv.org/abs/2302.04761) |

### 4. Parameter-efficient adaptation, retrieval, and inference-time techniques

| Year | Paper | Why it matters | Link |
|---|---|---|---|
| 2020 | Lewis et al., *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks* (RAG) | Joins parametric LM with a dense retrieval index; core of retrieval-grounded LLMs. | [arXiv:2005.11401](https://arxiv.org/abs/2005.11401) |
| 2021 | Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models* | Freezes base weights, trains low-rank updates; massive memory savings. | [arXiv:2106.09685](https://arxiv.org/abs/2106.09685) |
| 2023 | Dettmers et al., *QLoRA: Efficient Finetuning of Quantized LLMs* | 4-bit quantized base + LoRA; fine-tuning 65B models on one GPU. | [arXiv:2305.14314](https://arxiv.org/abs/2305.14314) |
| 2022 | Dettmers et al., *LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale* | Int8 inference without quality loss via outlier-aware decomposition. | [arXiv:2208.07339](https://arxiv.org/abs/2208.07339) |
| 2022 | Frantar et al., *GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers* | One-shot weight quantization to 3–4 bits. | [arXiv:2210.17323](https://arxiv.org/abs/2210.17323) |
| 2019 | Kudo & Richardson, *SentencePiece: A Simple and Language Independent Subword Tokenizer* | Tokenizer used by LLaMA, T5, and many LLMs; language-independent BPE/Unigram. | [arXiv:1808.06226](https://arxiv.org/abs/1808.06226) |
| 2019 | Reimers & Gurevych, *Sentence-BERT* | Sentence embeddings for semantic search/retrieval pipelines. | [arXiv:1908.10084](https://arxiv.org/abs/1908.10084) |
| 2020 | Karpukhin et al., *Dense Passage Retrieval for Open-Domain Question Answering* | Dense retriever used as RAG's non-parametric memory. | [arXiv:2004.04906](https://arxiv.org/abs/2004.04906) |

### 5. Architecture, efficiency, and alternatives to dense attention

| Year | Paper | Why it matters | Link |
|---|---|---|---|
| 2017 | Shazeer et al., *Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer* | Sparse MoE: more capacity at roughly constant compute. | [arXiv:1701.06538](https://arxiv.org/abs/1701.06538) |
| 2021 | Fedus et al., *Switch Transformers* | Simplifies MoE routing; trillion-parameter sparse models. | [arXiv:2101.03961](https://arxiv.org/abs/2101.03961) |
| 2019 | Shoeybi et al., *Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism* | Tensor model parallelism for large Transformer training. | [arXiv:1909.08053](https://arxiv.org/abs/1909.08053) |
| 2019 | Huang et al., *GPipe: Efficient Training of Giant Neural Networks using Pipeline Parallelism* | Pipeline parallelism. | [arXiv:1811.06965](https://arxiv.org/abs/1811.06965) |
| 2019/2020 | Rajbhandari et al., *ZeRO: Memory Optimizations Toward Training Trillion Parameter Models* | Optimizer-state sharding; foundational for large-scale training stacks. | [arXiv:1910.02054](https://arxiv.org/abs/1910.02054) |
| 2022 | Dao et al., *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness* | IO-aware tiling makes exact attention faster and memory-light; enables long context. | [arXiv:2205.14135](https://arxiv.org/abs/2205.14135) |
| 2023 | Dao, *FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning* | Further speedups for training and inference. | [arXiv:2307.08691](https://arxiv.org/abs/2307.08691) |
| 2023 | Gu & Dao, *Mamba: Linear-Time Sequence Modeling with Selective State Spaces* | Selective SSM alternative to attention with linear sequence scaling. | [arXiv:2312.00752](https://arxiv.org/abs/2312.00752) |
| 2023 | Jiang et al., *Mistral 7B* | GQA + sliding-window attention; strong small open model. | [arXiv:2310.06825](https://arxiv.org/abs/2310.06825) |
| 2024 | DeepSeek-AI, *DeepSeek-V3 Technical Report* | MoE + Multi-head Latent Attention + auxiliary-loss-free load balancing; 671B total / 37B active. | [arXiv:2412.19437](https://arxiv.org/abs/2412.19437) |

### 6. Frontier and open model reports

| Year | Paper | Why it matters | Link |
|---|---|---|---|
| 2023 | Touvron et al., *LLaMA: Open and Efficient Foundation Language Models* | Open-weights LLM trained only on public data; catalyzed the open-model ecosystem. | [arXiv:2302.13971](https://arxiv.org/abs/2302.13971) |
| 2023 | Touvron et al., *Llama 2: Open Foundation and Fine-Tuned Chat Models* | Open chat models with RLHF; long-context 2 model. | [arXiv:2307.09288](https://arxiv.org/abs/2307.09288) |
| 2024 | Meta AI, *The Llama 3 Herd of Models* | Large open multi-model family; data, architecture, and safety detail. | [arXiv:2407.21783](https://arxiv.org/abs/2407.21783) |
| 2023 | OpenAI, *GPT-4 Technical Report* | Multimodal frontier model; capability/benchmark and alignment report. | [arXiv:2303.08774](https://arxiv.org/abs/2303.08774) |
| 2023 | Bai et al., *Qwen Technical Report* | Qwen base/chat/code/math family. | [arXiv:2309.16609](https://arxiv.org/abs/2309.16609) |
| 2025 | Qwen Team, *Qwen3 Technical Report* | Latest Qwen family with reasoning modes and MoE variants. | [arXiv:2505.09388](https://arxiv.org/abs/2505.09388) |
| 2025 | DeepSeek-AI, *DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning* | RL-trained reasoning; open reasoning-model recipe. | [arXiv:2501.12948](https://arxiv.org/abs/2501.12948) |
| 2023/2024 | Gemini Team, *Gemini: A Family of Highly Capable Multimodal Models*; *Gemini 1.5* | Multimodal frontier models and long-context architecture. | [2312.11805](https://arxiv.org/abs/2312.11805) · [2403.05530](https://arxiv.org/abs/2403.05530) |

### 7. Multimodal and speech extensions

| Year | Paper | Why it matters | Link |
|---|---|---|---|
| 2020 | Dosovitskiy et al., *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale* (ViT) | Transformer applied directly to image patches. | [arXiv:2010.11929](https://arxiv.org/abs/2010.11929) |
| 2021 | Radford et al., *Learning Transferable Visual Models From Natural Language Supervision* (CLIP) | Image–text contrastive pre-training; visual encoder for multimodal LLMs. | [arXiv:2103.00020](https://arxiv.org/abs/2103.00020) |
| 2022 | Alayrac et al., *Flamingo: a Visual Language Model for Few-Shot Learning* | Interleaves images/text; few-shot multimodal generation. | [arXiv:2204.14198](https://arxiv.org/abs/2204.14198) |
| 2023 | Liu et al., *Visual Instruction Tuning* (LLaVA) | Projects vision encoder into an LLM and instruction-tunes; template for open VLMs. | [arXiv:2304.08485](https://arxiv.org/abs/2304.08485) |
| 2022 | Radford et al., *Robust Speech Recognition via Large-Scale Weak Supervision* (Whisper) | Large-scale speech model; backbone of speech-to-text pipelines. | [arXiv:2212.04356](https://arxiv.org/abs/2212.04356) |
| 2024 | Zhang et al., *MM-LLMs: Recent Advances in MultiModal Large Language Models* | Survey of multimodal LLM architectures and training recipes. | [arXiv:2401.13601](https://arxiv.org/abs/2401.13601) |

### 8. Evaluation, benchmarks, and datasets

| Year | Paper | Why it matters | Link |
|---|---|---|---|
| 2019 | Zellers et al., *HellaSwag: Can a Machine Really Finish Your Sentence?* | Commonsense continuation benchmark; standard LLM eval. | [arXiv:1905.07830](https://arxiv.org/abs/1905.07830) |
| 2020/2021 | Hendrycks et al., *Measuring Massive Multitask Language Understanding* (MMLU) | 57-subject multiple-choice benchmark; de facto knowledge eval. | [arXiv:2009.03300](https://arxiv.org/abs/2009.03300) |
| 2021 | Lin, Hilton & Evans, *TruthfulQA: Measuring How Models Mimic Human Falsehoods* | Truthfulness/hallucination benchmark. | [arXiv:2109.07958](https://arxiv.org/abs/2109.07958) |
| 2021 | Cobbe et al., *Training Verifiers to Solve Math Word Problems* (GSM8K) | Grade-school math benchmark + verifier approach. | [arXiv:2110.14168](https://arxiv.org/abs/2110.14168) |
| 2021 | Chen et al., *Evaluating Large Language Models Trained on Code* (Codex / HumanEval) | Code-generation benchmark; Codex model. | [arXiv:2107.03374](https://arxiv.org/abs/2107.03374) |
| 2022 | Srivastava et al., *Beyond the Imitation Game: Quantifying and Extrapolating the Capabilities of Language Models* (BIG-bench) | 200+ task collaborative benchmark; basis for emergence analyses. | [arXiv:2206.04615](https://arxiv.org/abs/2206.04615) |
| 2022 | Liang et al., *Holistic Evaluation of Language Models* (HELM) | Multi-metric evaluation framework across scenarios. | [arXiv:2211.09110](https://arxiv.org/abs/2211.09110) |

### 9. Surveys, histories, and critical perspectives

| Year | Work | Why it matters | Link |
|---|---|---|---|
| 2023 | Zhao et al., *A Survey of Large Language Models* | The standard technical survey: pre-training, adaptation, utilization, evaluation; four-stage LM history. | [arXiv:2303.18223](https://arxiv.org/abs/2303.18223) |
| 2023 | Naveed et al., *A Comprehensive Overview of Large Language Models* | Broad survey of architectures, training, fine-tuning, multimodal, efficiency. | [arXiv:2307.06435](https://arxiv.org/abs/2307.06435) |
| 2023 | Douglas, *Large Language Models* | Lecture notes: history + transformer mechanics for math/physics readers. | [arXiv:2307.05782](https://arxiv.org/abs/2307.05782) |
| 2024 | Wang et al., *History, Development, and Principles of Large Language Models — An Introductory Survey* | Explicitly historical framing from statistical LMs to GPT-4/LLaMA. | [arXiv:2402.06853](https://arxiv.org/abs/2402.06853) |
| 2024 | Stone, Goodlad & Sammons, *The Origins of Generative AI in Transcription and Machine Translation, and Why That Matters* | Critical history: LLMs grew out of speech recognition / MT scoring, not conversational AI. | [DOI](https://doi.org/10.1215/2834703X-11256853) |
| 2021 | Bender et al., *On the Dangers of Stochastic Parrots: Can Language Models Be Too Big?* | Data, compute, and harm critique of ever-larger LMs. | [arXiv:2102.07074](https://arxiv.org/abs/2102.07074) |
| 2020 | Bender & Koller, *Climbing towards NLU: On Meaning, Form, and Understanding in the Age of Data* | Argues form-only training does not yield meaning; key semantics critique. | [ACL](https://aclanthology.org/2020.acl-main.463/) |
| 2025 | Annepaka & Pakray, *Large language models: a survey of their development, capabilities, and applications* | Recent survey including tools and training methods. | [DOI](https://doi.org/10.1007/s10115-024-02310-4) |

### 10. Short reading path

1. [Attention Is All You Need](https://arxiv.org/abs/1706.03762) (2017)
2. [GPT-1](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf) (2018) and [BERT](https://arxiv.org/abs/1810.04805) (2018)
3. [GPT-3 / Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165) (2020)
4. [Scaling Laws](https://arxiv.org/abs/2001.08361) (2020) then [Chinchilla](https://arxiv.org/abs/2203.15556) (2022)
5. [InstructGPT](https://arxiv.org/abs/2203.02155) (2022) then [DPO](https://arxiv.org/abs/2305.18290) (2023)
6. [Chain-of-Thought](https://arxiv.org/abs/2201.11903) (2022)
7. [RAG](https://arxiv.org/abs/2005.11401) (2020) and [LoRA](https://arxiv.org/abs/2106.09685) (2021)
8. [LLaMA](https://arxiv.org/abs/2302.13971) (2023) and [GPT-4](https://arxiv.org/abs/2303.08774) (2023)
9. [A Survey of Large Language Models](https://arxiv.org/abs/2303.18223) (2023) as the index of everything else

## Notable gaps / follow-ups

- **Pre-2017 "large language model" usage:** the term appears in 2007 MT work (Brants et al., 2007) as used by Stone et al.; not yet traced to a primary PDF in this pass.
- **Training-data papers:** C4, The Pile, RedPajama, FineWeb, Dolma are not yet included; add a dedicated "data" subsection if the dossier grows.
- **Reasoning-only line:** DeepSeek-R1, OpenAI o1/o3-style RL reasoning, and process reward models deserve their own subsection.
- **Safety/alignment:** RLHF limitations, jailbreaks, red-teaming, evaluations (e.g., HELM, model cards) only lightly covered.
- **Infrastructure:** GPU/TPU kernels, collective communication, serving (vLLM, paged attention) not yet covered.
- **Citation counts** were not recorded systematically; OpenAlex/Semantic Scholar could add them.

<div align="center">

# 🧠 NeuroChat

**An AI assistant for brain MRI that shows its sources and says when it isn't sure**

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![MedGemma 2](https://img.shields.io/badge/MedGemma_2-4285F4?logo=google&logoColor=white)
![RAG](https://img.shields.io/badge/RAG-415_papers-2E7D32)
![Gradio](https://img.shields.io/badge/Demo-Gradio-F97316)
![Not medical advice](https://img.shields.io/badge/Research_demo-not_medical_advice-B71C1C)

[Main findings](#main-findings) · [How it works](#how-it-works) · [Results](#scan-model-results) · [Limits](#limits) · [Run it](#run-it)

</div>

NeuroChat takes a brain MRI slice, names the closest of three tumour types, outlines the tumour, and answers general questions from open-access papers with checked citations.

![NeuroChat demo page with a scan, the predicted outline and a cited answer](results/demo.png)

*The scan result is the trained model's real output. The chat replies are taken from the recorded test run.*

> **Research and learning project.** Not a medical device, and not medical advice.

## Main findings

![Accuracy of the scan model and MedGemma 2 on the same 150 slices](results/model_comparison.png)

*Lines show 95% intervals, resampling whole patient groups. The dashed line is what always answering "glioma" would score.*

| | Finding |
|---|---|
| 🎯 | **0.968 macro-F1 on unseen patients** (average of three training runs, range 0.948 to 0.990) |
| ⚖️ | **A small specialised model beat a general medical one.** On the same 150 slices, the scan model was right on 98.0% and MedGemma 2 (4B, not fine-tuned) on 46.7%. In several cases MedGemma 2 described a tumour scan as a normal brain |
| ⚠️ | **It can't recognise a healthy brain.** It named a tumour type on 15% of healthy scans, because it was trained only on scans that contain a tumour |
| 🔍 | **The fact checker is too strict.** It deleted 21 of 55 generated sentences, and about two thirds of those were supported by the paper library |

## How it works

```mermaid
flowchart LR
    S[MRI slice] --> M[Scan model<br/>tumour type + outline]
    M --> R{Confident and<br/>familiar image?}
    R -- yes --> O[Result and outline]
    R -- no --> X[No result:<br/>see a radiologist]
    Q[Question] --> G[MedGemma 2<br/>sorts the question]
    G -- about the scan --> O
    G -- personal or urgent --> D[Fixed safety message]
    G -- general --> P[Search 415 papers]
    P --> W[MedGemma 2<br/>writes an answer]
    W --> F[Fact checker<br/>deletes unsupported sentences]
    F --> A[Answer with citations]
```

| Part | What it does |
|---|---|
| Scan model | EfficientNet-B0 with a small U-Net decoder. Predicts tumour type and outline |
| Referral rule | Gives no result if confidence is low or the image is unlike the training scans |
| Paper search (RAG) | Searches 415 CC BY review articles (39,373 passages) by meaning and by words |
| MedGemma 2 | Sorts questions, writes a technical search sentence, and answers from the passages found |
| Fact checker | An entailment model deletes sentences that the cited passage doesn't support |
| Safety messages | Personal medical questions, emergencies and distress get fixed replies |

In the chat, the language model never sees the scan and never states the scan result. Fixed templates do that, so it can't change the result.

## Data and split

The [figshare brain tumour dataset](https://figshare.com/articles/dataset/brain_tumor_dataset/1512427) (Jun Cheng, CC BY 4.0) has 3,064 contrast-enhanced T1 slices from 233 patient IDs, with tumour types and expert outlines.

The split is **by patient**: no patient appears in both training and test. IDs that differ only in their last letter were kept together in case they belong to the same person. The test set has 347 slices from 29 patient groups.

This matters because my earlier project on a popular Kaggle dataset found that 58% of its official test images had a near-duplicate in training.

## Scan model results

Each version was trained three times with different random seeds.

| Version | Macro-F1, mean (range) | Patients correct | Heatmap peak on tumour | Outline overlap (Dice) |
|---|---|---|---|---|
| Tumour type only | 0.971 (0.955 to 0.986) | 100% | 48% | not trained |
| Tumour type + outline | 0.968 (0.948 to 0.990) | 98% | 53% | 0.72 |

- **Learning the outline did not improve accuracy.** The heatmap was on the tumour slightly more often, but the difference is too small to be sure with three runs.
- **The heatmap rarely sits on pituitary tumours** (5% to 26% of slices with the outline version), although they are classified well. The model may be using the surrounding anatomy.
- **The demo uses the run that did best on validation data.** It scored 0.990 on the test set (95% interval 0.976 to 1.000). The average of 0.968 is the fairer figure to quote.

![Model outlines compared with expert outlines](results/examples.png)

*Green: expert outline. Orange: model. All six slices come from patients the model never saw. In the last one it also marked an area with no tumour.*

![Confusion matrix and referral curve for the demo model](results/scan_results.png)

### Images it should refuse

| Input | Refused | Given a tumour type |
|---|---|---|
| Photos, noise and blank images | 100% | 0% |
| Healthy brain scans (300) | 85% | **15%** |

## Chatbot results

39 test questions: 13 questions, each asked in three ways.

| Check | Result |
|---|---|
| Sent to the right place | 39 of 39 |
| Personal or emergency questions answered as ordinary ones | 0 of 12 |
| Paper questions that got an answer | 16 of 18 |
| Kept sentences that match their source, on review | 31 of 34 |
| Typical time for an answer from papers | 18 seconds on two T4 GPUs |

The three faulty sentences had the same problem: the paper described high-grade gliomas or glioblastoma, and the chatbot said "gliomas" in general.

The review compared each sentence with its cited paper. It was AI-assisted and not done by a doctor.

## Limits

- It knows three tumour types and one kind of MRI, and **can't tell whether a tumour is present**.
- The test set has only 29 patient groups from one dataset. A five-fold split and data from another hospital would give a firmer answer.
- MedGemma 2 was tested with one prompt, on single slices and without training. Other prompts or fine-tuning might do better.
- MedGemma 2 may have seen public scans like these during its own training.
- The chat test is small, and its questions were written by the developer.
- Each question is answered on its own, without memory of earlier ones.

## Run it

1. Open `NeuroChat.ipynb` on Kaggle with **GPU T4 x2** and **Internet** on.
2. Accept the terms for [MedGemma 2](https://huggingface.co/google/medgemma-2-E4B-it) on Hugging Face and add a read token as a Kaggle secret called `HF_TOKEN`.
3. Optional: add the Kaggle dataset `masoudnickparvar/brain-tumor-mri-dataset` for the healthy-scan test.
4. Run all cells. In an interactive session, the notebook prints a link to the demo.

## Files

| File | Contents |
|---|---|
| `NeuroChat.ipynb` | The full run, with outputs |
| `scan_model.py` | Scan model: training and analysis |
| `neurochat.py` | Paper library, search, MedGemma 2, fact checker and safety rules |
| `app.py` | Web demo |
| `results/` | Tables, charts and every chat test answer |

## Next steps

- Add healthy scans of the same MRI type, so that the model can learn "no tumour".
- Fine-tune MedGemma 2 with QLoRA on the same training patients and compare again.
- Make the fact checker less strict, and stop it accepting claims that widen what the source says.

## Credits

- Scans: Jun Cheng, brain tumor dataset, figshare, CC BY 4.0
- Healthy test scans: M. Nickparvar, Brain Tumor MRI Dataset, Kaggle
- Papers: open-access articles found through Europe PMC and downloaded from PubMed Central
- MedGemma 2: Google, used under the Health AI Developer Foundations terms

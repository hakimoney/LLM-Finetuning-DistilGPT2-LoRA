# Lab 2 - LLM Fine-tuning (DistilGPT2) + LoRA + Prompting

## Vue rapide
- Projet: fine-tuning de distilgpt2 sur Tiny Shakespeare; comparaison full FT vs LoRA; tests de prompting et de catastrophic forgetting.
- Notebook principal: `lab2.ipynb` (sections Part 0-8 + Final Report a remplir).
- Notebook de reference code-only: `Lab2_LLM_Finetune_with_code (1).ipynb` (version epuree pour copier/coller au besoin).
- Rapport: `Final Report-lab2.pdf` a completer avec vos mesures et analyses.

## Prerequis
- Python 3.10+; GPU CUDA recommande (CPU possible mais lent).
- Bibliotheques: `torch`, `transformers`, `datasets`, `peft`, `accelerate`, `evaluate`, `numpy` (+ `bitsandbytes` si vous testez le 4-bit), `ipykernel` et `jupyter` pour l execution du notebook.
- Acces internet requis pour telecharger le jeu Tiny Shakespeare (`Trelis/tiny-shakespeare`) et les poids `distilgpt2`.

## Mise en place rapide (exemple)
1. `python -m venv .venv` puis `..\.venv\Scripts\activate` sur Windows.
2. `pip install torch transformers datasets peft accelerate evaluate bitsandbytes ipykernel jupyter`
3. `python -m ipykernel install --user --name lab2-llm`
4. `jupyter lab` (ou `jupyter notebook`), puis ouvrir `lab2.ipynb`.

## Utilisation
- Lancer les cellules dans l ordre: data, tokenization, baseline, full fine-tune, LoRA, generations, forgetting test, ablation (r=1,8,64).
- Les checkpoints s ecrivent dans `./ft-distilgpt2`, `./lora-distilgpt2` et `./lora-rank-*`.
- `compute_ppl` affiche les perplexites validation; recopiez-les dans la section Final Report du PDF.
- Les generations comparent baseline / full FT / LoRA sur les memes prompts; re-executer ces cellules apres l entrainement pour eviter de relancer le training.
- La boucle d ablation imprime le pourcentage de parametres entrainables et la PPL pour chaque rang.

## Conseils
- Si vous etes limite en VRAM/CPU, reduisez `per_device_train_batch_size`, `block_size`, ou `num_train_epochs`.
- Gardez la temperature et `top_p` coherents entre les modeles pour comparer les sorties.
- Evitez de melanger GPU et CPU au milieu du notebook: gardez la meme `device` pour toutes les sections.

## Livraison attendue
- Remplir `Final Report-lab2.pdf` avec: tableau PPL (baseline / full FT / LoRA), generations alignees pour au moins deux prompts, notes de prompt engineering (zero/few-shot, template), analyse catastrophic forgetting, tableau d ablation LoRA (r=1,8,64) et 35 bullet points de takeaways.

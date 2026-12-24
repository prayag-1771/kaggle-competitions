# Kaggle: one-page notes

*From the 5 videos **[V1-V5]**, plus written sources **[W]**. Key at the bottom.*

## 1. Pick the competition
- Join **early**, not in the last days: most of the value is the live community. Most run 1 to 4 months. [V1]
- Skip it if the data is flawed, luck decides it, or it doesn't suit the skills you want to build. [V2]
- Read Overview, then **Evaluation (twice)**, Data, pinned Q&A, Code, Rules. Check the team-merge deadline. [V1]

## 2. The 3 steps (world no. 1's method) [V2]
1. **Simple pipeline, end to end:** data -> simplest model -> validation -> the exact competition metric. *Don't continue until your validation is trustworthy.*
2. **Try as many ideas as possible, keeping the model small.** About 99% fail; whoever tests the most usually wins. Get ideas from papers, GitHub and past solutions to similar competitions.
3. **Scale up only in the last 2-3 weeks:** bigger model, more data, higher image resolution.

**What to try in step 2:** clean noisy data, external data, augmentation, other losses, tuning, post-processing rules.

## 3. What wins
- **Understand the problem and the data**, not just the model. Many people only copy-paste models. [V4]
- **Features from domain knowledge** beat thousands of random ones. [V5]
- **Small models can win**, especially on small data. [V4]
- **Augmentation:** images: Albumentations, test one at a time on validation. Text: translate to French and back. [V4]
- **Ensemble at the end:** average class probabilities, voting, stacking, hill climbing. [V3, V5]
- **Final boost:** average several seeds, then retrain on 100% of the data. [W]

## 4. Don't get fooled by the score
- The public leaderboard is only part of the test set (20% in V3's competition). The **private** one decides. [V1, V3]
- A bad test score isn't always overfitting: check for duplicates, and for test data that differs from train. [V4]
- Match validation to the test set: time data -> `TimeSeriesSplit`; users/patients -> `GroupKFold`. Leakage is the top mistake. [W]

## 5. Use the community
- Read **every** discussion and follow the forum; key tricks get posted there. [V1, V3, V4]
- Sort notebooks by best score and most votes. Run one early to learn how submission works. [V1]
- **Never share code or ideas privately outside your team.** It's against the rules. [V1]

## 6. For internships
- Kaggle helps you get **noticed**, mostly by startups. Big tech still tests maths and coding. [V4]
- Aim for **Expert**, not Master. Notebook medals are the quicker route: V3 got there with about two weekends of work. [V3]
- Share your work and post what you learned on LinkedIn. [V3, V5]
- Cloned projects don't stand out; build one original, deployed project. [V3, V5, W]
- Expect a short take-home ML task; practise solving one in 1-2 hours. [V5]

---
**Videos:** V1 [Rob Mulla](https://www.youtube.com/watch?v=4BOtr1PZ2D8) · V2 [AI Stories](https://www.youtube.com/watch?v=70DvUSPFUZc) · V3 [Aditya Ghai](https://www.youtube.com/watch?v=ZEGhubAzfAE) · V4 [Ghazi with Firas Baba](https://www.youtube.com/watch?v=in0miFAiwZA) · V5 [Sreemanti Dey](https://www.youtube.com/watch?v=uvF0kceiq1I)
**Written:** [Mulla interview](https://analyticsindiamag.com/ai-features/interview-kaggle-grandmaster-rob-mulla) · [NVIDIA panel](https://developer.nvidia.com/blog/kaggle-grandmasters-unveil-winning-strategies-for-data-science-superpowers/) · [NVIDIA tabular playbook](https://developer.nvidia.com/blog/?p=106088) · [Dey article](https://learn.educative.io/the-ai-project-that-got-me-hired-as-an-ml-engineer)

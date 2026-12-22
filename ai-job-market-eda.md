# AI job market analysis

**UC Berkeley MIDS, spring 2026. Team of four.**

We looked at what separates the highest- and lowest-paying AI job postings in the US.

## Data

A Kaggle dataset of 1,500 AI job postings from 2025 and 2026, of which 515 are in the US. We compared postings in the top 25% of salaries ($272,500 and up) with those in the bottom 25% ($172,500 and below).

## My part

I created the repository and analyzed how salary relates to education level and industry.

Median US salary by education required:

| Education | Median salary | Postings |
|---|---|---|
| Associate's | $182,500 | 108 |
| Bootcamp or self-taught | $214,000 | 105 |
| Bachelor's | $220,000 | 99 |
| Master's | $231,000 | 101 |
| PhD | $241,000 | 102 |

Salary rises with education, and the biggest step is from an associate's degree to anything above it. Industry was a weaker signal, because salaries vary widely within each one.

## What the team found

- **Experience matters.** Senior and lead roles make up the high-salary profile.
- **Common skills aren't the best-paid ones.** Python, SQL and cloud are requested most, while system design, LLMs and LangChain have the highest medians.
- **City matters more than remote status.** Combining the two gives an $80K gap, from hybrid roles in Austin ($181K) to on-site roles in New York ($261K).

## Limits

The dataset hasn't been independently verified, and some city groups are small. The results describe these postings and don't show what causes higher pay.

**Tools:** Python, pandas, seaborn, Matplotlib, Jupyter

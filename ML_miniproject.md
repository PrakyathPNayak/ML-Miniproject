# Machine Learning Pipeline for Political Bias Classification in News and Social Media

## Introduction

This report presents a machine learning pipeline developed to categorize news articles and tweets by their political bias, specifically distinguishing between Democratic and Republican leaning texts. The approach explores various preprocessing steps and classical classification models to understand their effectiveness on social media and news content.

---

## Methodology

### Data Cleaning Pipeline

- **URL Removal**: URLs are excised using regex to avoid models learning domain-specific or campaign-related biases.
- **Handles and Hashtags**: Different experimental configurations handle Twitter-specific artifacts differently—removing handles to eliminate author identity influence, optionally preserving or removing hashtags to test their impact on model generalization.
- **Punctuation Removal**: A Unicode-aware regex removes diverse punctuation characters, including smart quotes and dashes; a fallback ASCII-only regex handles cases with unusual symbols.
- **Lowercasing and Whitespace**: Text is normalized to lowercase and consecutive whitespace is standardized to ensure uniform tokenization.
- **Debugging Samples**: Examples are logged to verify effectiveness of preprocessing variants.

### Feature Extraction

- Vocabulary formed by tokenizing the cleaned corpus, retaining terms that appear in multiple documents, capping vocabulary size (~2,400-2,600 terms) to balance feature richness and noise control.
- Encoding strategies:
  - **Bernoulli NB**: Converts documents to binary vectors indicating presence or absence of each token.
  - **Multinomial NB**: Uses token frequency counts, capturing term repetition intensity.
- Vocabulary and encoding schemes are consistent across train and test splits to prevent leakage.

### Machine Learning Models

- **Bernoulli Naive Bayes**: Utilizes binary features with Laplace smoothing ($\alpha=1.0$), modeling feature presence probabilities.
- **Multinomial Naive Bayes**: Models term frequency distributions with similar smoothing.
- **Linear SVC**: Employs frequency features and hyperparameter-tuned penalty $C$ to maximize macro F1-score on a validation set.

### Preprocessing Variants Tested

- `no_handles_no_hashtags_no_punct`: Strips handles, hashtags, and punctuation for maximal text normalization.
- `keep_all`: Retains all Twitter text elements including user mentions and hashtags.
- `keep_hashtags`: Removes handles but preserves hashtags and punctuation.

These variants enable evaluation of how social media artifacts influence political bias classification accuracy and robustness.

---

## Results

| Preprocessing                 | Model           | Accuracy | Macro Precision | Macro Recall | Macro F1 |
| :---------------------------- | :-------------- | :------- | :-------------- | :----------- | :------- |
| `no_handles_no_hashtags_no_punct` | Bernoulli NB    | 0.955    | 0.947           | 0.905        | 0.924    |
| `no_handles_no_hashtags_no_punct` | Multinomial NB  | 0.972    | 0.950           | 0.960        | 0.955    |
| `no_handles_no_hashtags_no_punct` | Linear SVC      | 0.961    | 0.941           | 0.931        | 0.936    |
| `keep_all`                     | Bernoulli NB    | 0.966    | 0.955           | 0.934        | 0.944    |
| `keep_all`                     | Multinomial NB  | **0.983**| **0.968**       | **0.978**    | **0.973**|
| `keep_all`                     | Linear SVC      | 0.978    | 0.964           | 0.964        | 0.964    |
| `keep_hashtags`                | Bernoulli NB    | 0.955    | 0.947           | 0.905        | 0.924    |
| `keep_hashtags`                | Multinomial NB  | 0.972    | 0.950           | 0.960        | 0.955    |
| `keep_hashtags`                | Linear SVC      | 0.972    | 0.950           | 0.960        | 0.955    |

- The highest accuracy and macro F1 were attained by the Multinomial Naive Bayes using the `keep_all` preprocessing, indicating that retaining hashtags and user mentions can help capture politically relevant context in tweets.
- Bernoulli NB and Linear SVC performed competitively but slightly behind Multinomial NB across all preprocessing variants.
- Little performance degradation was observed when removing handles and hashtags, suggesting robustness to social media noise.

---

## Evaluation on News Articles

- The models trained on tweet data showed diminished effectiveness when evaluated on political news articles, highlighting domain adaptation challenges.
- Multinomial NB and Linear SVC were somewhat more effective in capturing article biases, but overall accuracy and F1 scores were moderate (~57-63%), underlining task complexity.

---

## Limitations

- The absence of manually validated and crowd-sourced news article labels restricted comprehensive evaluation on news media.
- Political handle mappings might be incomplete, reducing training label accuracy.
- Models trained primarily on tweets may not generalize perfectly to longer and stylistically diverse news content.

---

## Conclusion

This work demonstrates that classical models such as Multinomial Naive Bayes and Linear SVC, leveraging frequency-based features, can achieve high accuracy in classifying political bias in tweets, especially when social media artifacts are preserved. However, the ability to generalize this performance to news articles remains limited, emphasizing the need for larger, more diverse training datasets and potentially more advanced models for robust text classification across domains.

Future work can involve enriching training sets with labeled news content, exploring neural language models, and experimenting with feature engineering to enhance cross-domain generalization.

---

# Неоднорідність і pruning у дереві рішень

## Навчальна мета

Навчитися пояснювати Gini, entropy, weighted impurity gain і cost-complexity pruning через конкретний вузол.

## Ключові поняття

- **impurity** — міра змішання класів у вузлі;
- **split gain** — зменшення неоднорідності після поділу;
- **max_depth** — максимальний шлях від кореня до листа;
- **min_samples_leaf** — мінімальний розмір листа;
- **ccp_alpha** — штраф за складність дерева.

## Gini й entropy

Для часток класів `p_k`:

$$
Gini=1-\sum_k p_k^2,
\qquad
Entropy=-\sum_k p_k\log_2(p_k).
$$

Приклад `[A,A,B,B]`:

```text
p_A=0.5
p_B=0.5
Gini=1-(0.25+0.25)=0.5
Entropy=-(0.5 log2 0.5 + 0.5 log2 0.5)=1
```

Поділ `[A,A]` і `[B,B]` дає impurity дітей `0`, тому gain дорівнює impurity батька.

```python
left_impurity = class_impurity(left_labels, "gini")
right_impurity = class_impurity(right_labels, "gini")
weighted = (len(left) / len(parent)) * left_impurity
weighted += (len(right) / len(parent)) * right_impurity
gain = class_impurity(parent, "gini") - weighted
```

## Чому маленький чистий вузол не має однакового значення

Weighted gain множить impurity child на частку спостережень у ньому. Тому чистий лист із одного спостереження не має тієї самої ваги, що чистий лист із 50 спостережень.

```mermaid
flowchart TD
    P["Батьківський вузол"] --> Split["Поріг xj <= t"]
    Split --> L["Лівий вузол: nL"]
    Split --> R["Правий вузол: nR"]
    L --> WL["weight nL/n × impurity(L)"]
    R --> WR["weight nR/n × impurity(R)"]
    WL --> Gain["Gain = impurity(P) - weighted children"]
    WR --> Gain
```

## Pruning

- менший `max_depth` обмежує число порогових питань;
- більший `min_samples_leaf` змушує залишити достатньо спостережень у листі;
- більший `ccp_alpha` додає штраф за складність і може обрізати weak branches.

Невеликий alpha не завжди дає обидві зміни одночасно: pruning прибирає гілки, які не компенсують свій complexity penalty.

## Вправа

1. Обчисліть Gini і entropy для `[0,0,0,1]`.
2. Перевірте поділ на `[0,0]` і `[0,1]`.
3. Поясніть, який gain отримано й яка гілка залишилася неоднорідною.
4. Додайте два додаткові спостереження до одного листа й порівняйте weighted gain.

## Типові помилки

- відкидати малі ймовірності в entropy замість перевірки `p > 0`;
- не зважувати child impurity;
- оцінювати impurity як accuracy;
- називати alpha навченою ознакою.

## Структура усної відповіді

Назвіть формулу, показайте батько/ліву/праву вагу, наведіть ручний приклад, назвіть edge case і поясніть trade-off одного pruning-параметра.


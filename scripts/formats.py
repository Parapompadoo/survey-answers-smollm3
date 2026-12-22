"""Other true forms of the same question (answer formats CES 2022-24 does not contain, built from the ones it does).

CES as coded here has questions with 2, 4, 5, 6 and 8 options only, in one option order. A model trained on those
forms alone answered by letter position: it broke when the options were reversed, and on a number of options it had
never trained on it scored worse than an equal split. A real answer can be shown in another form without inventing
anything:

  reverse      the same options in reverse order (the letter of an answer changes, nothing else)
  favor        Support / Oppose named Favor / Oppose
  collapse     a scale merged into fewer steps: "Strongly agree" and "Somewhat agree" both count as "Agree"
  no_not_sure  a scale without its "Not sure" option, among the people who gave an opinion
  collapse+no_not_sure   both

Together they give every number of options from 2 to 8. train.py shows a third of the training examples in one of
these forms.

A variant is (new option labels, mapping): mapping[j] is the position of original option j among the new options,
-1 when the option is dropped.
"""
import numpy as np

COLLAPSE = {    # answer scale -> (merged labels, new position of each original option)
    "Strongly agree | Somewhat agree | Neither agree nor disagree | Somewhat disagree | Strongly disagree":
        ("Agree | Neither agree nor disagree | Disagree", [0, 0, 1, 2, 2]),
    "Strongly approve | Somewhat approve | Somewhat disapprove | Strongly disapprove | Not sure":
        ("Approve | Disapprove | Not sure", [0, 0, 1, 1, 2]),
    "Greatly increase | Slightly increase | Maintain | Slightly decrease | Greatly decrease":
        ("Increase | Maintain | Decrease", [0, 0, 1, 2, 2]),
    "Increased a lot | Increased somewhat | Stayed about the same | Decreased somewhat | Decreased a lot":
        ("Increased | Stayed about the same | Decreased", [0, 0, 1, 2, 2]),
    "Gotten much better | Gotten somewhat better | Stayed about the same | Gotten somewhat worse | Gotten much worse | Not sure":
        ("Gotten better | Stayed about the same | Gotten worse | Not sure", [0, 0, 1, 2, 2, 3]),
    "Very Liberal | Liberal | Somewhat Liberal | Middle of the Road | Somewhat Conservative | Conservative | Very Conservative | Not sure":
        ("Liberal | Middle of the Road | Conservative | Not sure", [0, 0, 0, 1, 2, 2, 2, 3]),
    "Mostly safe | Somewhat safe | Somewhat unsafe | Mostly unsafe": ("Safe | Unsafe", [0, 0, 1, 1]),
    "A great deal | A fair amount | Not very much | None at all": ("A great deal or a fair amount | Not very much or none at all", [0, 0, 1, 1]),
}


def variants(item):
    """{name: (new opt_labels, mapping)} for every other form this question can take in training."""
    if item["format"] == "select_all":
        return {"reverse": (item["opt_labels"], [0, 1])}
    labels = item["opt_labels"].split(" | ")
    out = {"reverse": (item["opt_labels"], list(range(len(labels))))}
    if item["opt_labels"] == "Support | Oppose":
        out["favor"] = ("Favor | Oppose", [0, 1])

    def without_not_sure(names, mapping):
        last = len(names) - 1
        return " | ".join(names[:-1]), [-1 if m == last else m for m in mapping]

    if labels[-1] == "Not sure" and len(labels) > 3:
        out["no_not_sure"] = without_not_sure(labels, list(range(len(labels))))
    if item["opt_labels"] in COLLAPSE:
        merged, mapping = COLLAPSE[item["opt_labels"]]
        out["collapse"] = (merged, mapping)
        if merged.endswith("| Not sure"):
            out["collapse+no_not_sure"] = without_not_sure(merged.split(" | "), mapping)
    return out


def apply(item, name):
    """(the question in form `name`, mapping, whether the options are shown in reverse order)."""
    labels, mapping = variants(item)[name]
    n = 2 if item["format"] == "select_all" else len(labels.split(" | "))
    return {**item, "opt_labels": labels, "n_opt": n}, mapping, name == "reverse"


def map_shares(shares, mapping):
    """Shares over the original options -> shares over the new options (dropped options left out, the rest scaled to
    add up to 1). All zeros when nothing is left (a person whose answer was the dropped option)."""
    shares, mapping = np.asarray(shares, float), np.asarray(mapping)
    out = np.zeros(mapping.max() + 1)
    np.add.at(out, mapping[mapping >= 0], np.nan_to_num(shares[:len(mapping)])[mapping >= 0])
    return out / out.sum() if out.sum() > 0 else out

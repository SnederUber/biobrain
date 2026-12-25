import random
import zlib


def sciq_choices(row):
    choices = [row["correct_answer"], row["distractor1"], row["distractor2"], row["distractor3"]]
    order = list(range(len(choices)))
    random.Random(zlib.crc32(row["question"].encode("utf-8"))).shuffle(order)
    return [choices[i] for i in order], order.index(0)

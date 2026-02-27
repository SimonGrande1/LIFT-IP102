from ._lt_data import LT_Dataset


class IP102(LT_Dataset):
    split_txt = {
        "train": "./datasets/IP102/train.txt",
        "val": "./datasets/IP102/val.txt",
        "test": "./datasets/IP102/test.txt",
    }
    classnames_txt = "./datasets/IP102/classnames.txt"

    def __init__(self, root, split="train", transform=None):
        super().__init__(root, split, transform)

        self.classnames = self.read_classnames()

    @classmethod
    def read_classnames(self):
        classnames = []
        with open(self.classnames_txt, "r") as f:
            lines = f.readlines()
            for line in lines:
                classnames.append(line.strip())
        return classnames

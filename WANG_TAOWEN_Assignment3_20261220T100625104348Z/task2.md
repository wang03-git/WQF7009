**2E · Model comparison.** On 618 test images the always-positive F1 is 0.770. The validation winner was ResNet18 (epoch 18, F1 0.985). The highest observed test F1 belongs to ResNet18. Test ranking cannot change the selected checkpoint.

**ResNet18** scored 0.882 test F1 (+0.112 vs baseline), precision 0.793 and recall 0.992. It missed 3 positives and flagged 100 negatives. Train minus validation F1 at selection was +0.011. From selection to the last epoch, training loss changed by -0.001 and validation loss by -0.002. These endpoint changes alone do not establish overfitting.

**VGG16** scored 0.869 test F1 (+0.099 vs baseline), precision 0.776 and recall 0.987. It missed 5 positives and flagged 110 negatives. Train minus validation F1 at selection was +0.015. From selection to the last epoch, training loss changed by -0.000 and validation loss by +0.002. Falling training loss alongside rising validation loss suggests overfitting.

**DenseNet121** scored 0.853 test F1 (+0.083 vs baseline), precision 0.745 and recall 0.997. It missed 1 positives and flagged 132 negatives. Train minus validation F1 at selection was +0.011. From selection to the last epoch, training loss changed by -0.021 and validation loss by -0.014. These endpoint changes alone do not establish overfitting.

Small differences on one split may reflect sampling variation. The positive fraction affects precision and F1. A missed positive and an unnecessary review also carry different costs that F1 does not encode.
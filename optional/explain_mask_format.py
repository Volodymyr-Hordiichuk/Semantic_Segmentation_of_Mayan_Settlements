import numpy as np
from PIL import Image
from pathlib import Path
import matplotlib.pyplot as plt


def explain_mask_structure():
    mask_dir = Path("Data_next/Y")
    masks = sorted([p for p in mask_dir.iterdir() if p.is_file() and p.suffix.lower() in ('.png', '.jpg')])

    if not masks:
            print("Nenasli sa ziadne masky v Data_next/Y")
            return

    sample_mask_path = masks[0]
    print(f"Analyza sample masky: {sample_mask_path.name}")
    print()

    mask_pil = Image.open(sample_mask_path)
    print(f"Format: {mask_pil.format}")
    print(f"Velkost: {mask_pil.size}")
    print(f"Mod: {mask_pil.mode}")
    print(f"Kanaly: {mask_pil.getbands()}")
    print()

    rgb_array = np.array(mask_pil.convert("RGB"))
    print("RGB informacia (to co vides v Paint):")
    print(f"  R min={rgb_array[:,:,0].min()}, max={rgb_array[:,:,0].max()}, priemer={rgb_array[:,:,0].mean():.1f}")
    print(f"  G min={rgb_array[:,:,1].min()}, max={rgb_array[:,:,1].max()}, priemer={rgb_array[:,:,1].mean():.1f}")
    print(f"  B min={rgb_array[:,:,2].min()}, max={rgb_array[:,:,2].max()}, priemer={rgb_array[:,:,2].mean():.1f}")
    print()

    # Slovak: V tomto projekte alpha kanal ignorujeme a masku vzdy analyzujeme z grayscale (L).
    if mask_pil.mode == "L":
        mask_array = np.array(mask_pil)
        source = "GRAYSCALE (L)"
    else:
        mask_array = np.array(mask_pil.convert("L"))
        source = "converted to GRAYSCALE (alpha ignored)"

    print(f"Maska zdroj: {source}")
    unique_vals = np.unique(mask_array)
    print(f"  Unikatne hodnoty v maske: {unique_vals}")
    print(f"  Min={int(mask_array.min())}, Max={int(mask_array.max())}")
    zeros = int((mask_array == 0).sum())
    max_vals = int((mask_array == 255).sum())
    total = mask_array.size
    print(f"  Pocet 0: {zeros} ({zeros/total*100:.2f}%)")
    print(f"  Pocet 255: {max_vals} ({max_vals/total*100:.2f}%)")

    # Slovak: odporucanie ako pouzit masku
    if set(unique_vals.tolist()) <= {0, 255}:
        print("  Odporucanie: maska je binarna (0 a 255). Mozno ju priamo pouzit.")
    else:
        # ak su medzihodnoty, navrhujeme threshold
        print("  Pozor: maska obsahuje medzihodnoty. Navrhujem binarizovat napr. prahom 127/255.")
        print("  Priklad: mask_bin = (mask_array > 127).astype(np.uint8) * 255")
    print()

    # Vykreslenie RGB kanalov (pre vizualnu kontrolu)
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes[0, 0].imshow(rgb_array)
    axes[0, 0].set_title("RGB kanaly (to co vidis v Paint)")
    axes[0, 0].axis("off")

    axes[0, 1].imshow(rgb_array[:, :, 0], cmap="Reds")
    axes[0, 1].set_title("R kanal")
    axes[0, 1].axis("off")

    axes[1, 0].imshow(rgb_array[:, :, 1], cmap="Greens")
    axes[1, 0].set_title("G kanal")
    axes[1, 0].axis("off")

    axes[1, 1].imshow(rgb_array[:, :, 2], cmap="Blues")
    axes[1, 1].set_title("B kanal")
    axes[1, 1].axis("off")

    plt.tight_layout()
    plt.savefig("rgb_channels.png", dpi=100, bbox_inches="tight")
    print("Ulozeny RGB analysis: rgb_channels.png")

    # Vykreslenie masky / alpha pre porovnanie
    fig2, axes2 = plt.subplots(1, 2, figsize=(12, 5))
    axes2[0].imshow(mask_array, cmap="gray")
    axes2[0].set_title(f"Maska ({source})")
    axes2[0].axis("off")

    axes2[1].imshow(rgb_array)
    axes2[1].set_title("RGB (vizualizacia)")
    axes2[1].axis("off")

    plt.tight_layout()
    plt.savefig("mask_vs_rgb.png", dpi=100, bbox_inches="tight")
    print("Ulozeny porovnanie maska vs RGB: mask_vs_rgb.png")

    print()
    print("DOLEZITE INFO:")
    print("1. PNG moze mat 4 kanaly: R, G, B a ALPHA")
    print("2. RGB kanaly su pre ludske oko (vizualizacia)")
    print("3. Maska vystupuje ako binarna alebo grayscale (0..255)")
    print("4. Ak maska obsahuje medzihodnoty, treba ju binarizovat prahom")


if __name__ == "__main__":
    explain_mask_structure()

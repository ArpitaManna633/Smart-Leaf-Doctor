"""Crop-specific treatment and prevention notes.

These are practical field steps for a student advisory demo. They are not a
pesticide prescription. Chemical products and doses should come from a local
agriculture office, because rules differ by region.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Advice:
    summary: str
    treatment: tuple[str, ...]
    prevention: tuple[str, ...]


def _entry(summary: str, treatment: list[str], prevention: list[str]) -> Advice:
    return Advice(summary, tuple(treatment), tuple(prevention))


_COMMON_PREVENTION = [
    "Use certified seed or seedlings when you can.",
    "Avoid overhead watering late in the day so leaves dry before night.",
    "Remove and destroy heavily infected crop residue instead of composting it.",
]


ADVICE: dict[str, Advice] = {
    "Tomato___Bacterial_spot": _entry(
        "Bacterial spot makes small dark, water-soaked lesions on leaves and fruit. It spreads in wet weather.",
        [
            "Remove badly spotted leaves and do not work among wet plants.",
            "Ask a local extension officer about a copper spray that is approved for tomato in your area.",
            "Stop overhead irrigation if the canopy stays wet for long periods.",
        ],
        [
            "Start with disease-free seed and resistant varieties where they are available.",
            "Rotate tomatoes away from pepper and other hosts for at least a season.",
            *_COMMON_PREVENTION[:2],
        ],
    ),
    "Tomato___Early_blight": _entry(
        "Early blight (usually Alternaria) starts as brown spots, often with rings, on older lower leaves.",
        [
            "Pick off the lowest infected leaves and keep them out of the compost.",
            "Mulch the soil so rain does not splash spores onto the plant.",
            "If spots keep climbing, ask about a fungicide labeled for early blight.",
        ],
        [
            "Rotate tomato and potato ground for two to three years.",
            "Stake plants so air can move through the canopy.",
            *_COMMON_PREVENTION,
        ],
    ),
    "Tomato___Late_blight": _entry(
        "Late blight (Phytophthora infestans) spreads very fast in cool, wet weather and can kill a crop.",
        [
            "Remove infected plants the same day if the diagnosis is confident. Do not compost them.",
            "Contact a local agriculture officer quickly. Waiting a few days can lose the field.",
            "Do not save seed or fruit from plants that had late blight.",
        ],
        [
            "Water the soil, not the leaves, and leave space between plants.",
            "Destroy volunteer tomato and potato plants, which can carry the pathogen.",
            "Watch the crop after cool rainy nights.",
        ],
    ),
    "Tomato___Leaf_mold": _entry(
        "Leaf mold prefers humid, still air. Yellow patches show on top and olive mold grows underneath.",
        [
            "Improve airflow: open a greenhouse, prune extra suckers, and space plants.",
            "Remove infected leaves and lower the humidity.",
            "Fungicide is a backup if cultural steps do not stop new spots.",
        ],
        [
            "Ventilate greenhouses and avoid wetting the foliage.",
            "Choose resistant varieties for covered production.",
            "Clear old leaves at the end of the season.",
        ],
    ),
    "Tomato___Septoria_leaf_spot": _entry(
        "Septoria causes many small round spots with dark margins and pale centers, starting on lower leaves.",
        [
            "Remove infected lower leaves as soon as spots appear.",
            "Mulch to block soil splash and avoid overhead water.",
            "Ask about a fungicide if the spotting is moving up the plant.",
        ],
        _COMMON_PREVENTION
        + ["Rotate away from tomato for two seasons and stake plants off the soil."],
    ),
    "Tomato___Spider_mites": _entry(
        "Two-spotted spider mites stipple leaves yellow and leave fine webbing. This is a pest, not a fungus.",
        [
            "Spray the undersides of leaves with water to knock mites off.",
            "Insecticidal soap or horticultural oil can help if the label allows tomato.",
            "Avoid broad insecticides that kill mite predators. They often make mites worse.",
        ],
        [
            "Do not let plants wilt. Mites build faster on drought-stressed leaves.",
            "Check the underside of leaves weekly in hot, dry weather.",
            "Keep dust down on paths beside the crop.",
        ],
    ),
    "Tomato___Target_spot": _entry(
        "Target spot shows brown lesions that can look like early blight, on leaves, stems, and fruit.",
        [
            "Remove spotted leaves and old debris.",
            "Keep the canopy dry and off the soil with stakes and mulch.",
            "Use a fungicide only if a local advisor confirms target spot and the product is labeled.",
        ],
        _COMMON_PREVENTION + ["Rotate tomato ground and avoid working plants when they are wet."],
    ),
    "Tomato___Yellow_leaf_curl_virus": _entry(
        "Tomato yellow leaf curl virus is spread by whiteflies. Leaves curl upward and turn yellow. There is no spray that cures an infected plant.",
        [
            "Pull out plants that are clearly infected so whiteflies do not carry the virus onward.",
            "Control whiteflies with yellow sticky traps and, if needed, a product your extension office recommends.",
            "Do not expect a fungicide to fix viral symptoms.",
        ],
        [
            "Use resistant varieties and insect-proof mesh in nurseries.",
            "Reflective mulch can reduce whitefly landing.",
            "Keep weeds down. They shelter whiteflies.",
        ],
    ),
    "Tomato___Mosaic_virus": _entry(
        "Mosaic virus mottles leaves light and dark green and can distort growth. It spreads on hands and tools.",
        [
            "Remove infected plants and bag them. Do not compost them.",
            "Wash hands and tools with soap after touching a suspect plant.",
            "People who handle tobacco should wash before touching tomatoes. Tobacco mosaic is easily carried.",
        ],
        [
            "Do not take cuttings from mottled plants.",
            "Control chewing insects, which can move some mosaic viruses.",
            "Start each season with clean seed and clean stakes.",
        ],
    ),
    "Tomato___Healthy": _entry(
        "This tomato leaf looks healthy.",
        [
            "No disease treatment is indicated from this photo.",
            "Keep the usual watering and feeding routine.",
        ],
        [
            "Check a few leaves each week, including the undersides.",
            "Stake, mulch, and water the soil rather than the foliage.",
            "Note this result in the history so you can compare later photos.",
        ],
    ),
    "Potato___Early_blight": _entry(
        "Early blight on potato begins on older leaves as brown spots, often after plants are stressed or flowering.",
        [
            "Remove the worst leaves if the attack is light.",
            "Keep plants evenly watered. Drought stress makes early blight worse.",
            "Ask about a protectant fungicide if spots spread quickly before tuber fill.",
        ],
        [
            "Rotate away from tomato and potato for two to three years.",
            "Destroy volunteer potato plants and old foliage.",
            "Hill soil so tubers are covered and less exposed to spores.",
        ],
    ),
    "Potato___Late_blight": _entry(
        "Potato late blight is the same fast pathogen as tomato late blight. It also rots tubers.",
        [
            "Destroy infected foliage. Do not compost it.",
            "Tell a local agriculture officer the same day if several plants wilt in wet weather.",
            "Do not store tubers from plants that had late blight with healthy tubers.",
        ],
        [
            "Plant certified seed potatoes.",
            "Avoid long periods of wet leaves.",
            "Harvest in dry weather and keep tubers dry in storage.",
        ],
    ),
    "Potato___Healthy": _entry(
        "This potato leaf looks healthy.",
        [
            "No disease treatment is indicated from this photo.",
            "Continue hilling so tubers stay covered.",
        ],
        [
            "Walk the field after rainy, cool weather. Late blight can appear suddenly.",
            "Use certified seed next season.",
            "Save this scan so you can compare if leaves change.",
        ],
    ),
    "Maize___Common_rust": _entry(
        "Common rust makes reddish-brown pustules that rub off on a finger. Sweet corn is hurt more than many field hybrids.",
        [
            "On a few plants, rust often needs no spray. Note how fast new leaves are covered.",
            "If pustules cover much of the upper leaves before grain fill, ask about a fungicide timing.",
            "Do not confuse the brown dust in the pustules with soil.",
        ],
        [
            "Choose resistant hybrids when rust is common locally.",
            "Balance nitrogen. Excess lush growth can favor rust.",
            "Bury or remove residue if rust was severe.",
        ],
    ),
    "Maize___Northern_leaf_blight": _entry(
        "Northern leaf blight makes long, canoe-shaped grey-green to tan lesions along the leaf.",
        [
            "Confirm the long lesion shape. Round spots are more often other diseases.",
            "Fungicide is worth discussing only when lesions reach the ear leaf during grain fill.",
            "Record the hybrid name with this scan so you can drop susceptible hybrids later.",
        ],
        [
            "Plant resistant hybrids. This is the most reliable control.",
            "Rotate and bury infected residue where blight was heavy.",
            "Avoid very dense planting that keeps leaves wet.",
        ],
    ),
    "Maize___Gray_leaf_spot": _entry(
        "Gray leaf spot makes rectangular grey-tan lesions limited by the leaf veins.",
        [
            "Note whether lesions are rectangular. That shape separates gray leaf spot from many other spots.",
            "Discuss a fungicide with an advisor if the ear leaf is threatened during grain fill.",
            "Hybrids differ a lot. Keep the hybrid name in your notes.",
        ],
        [
            "Rotate out of continuous maize where residue holds the fungus.",
            "Use resistant hybrids and avoid leaving a thick mat of old leaves on the surface.",
            "Tillage that buries residue reduces early infection, where tillage is acceptable.",
        ],
    ),
    "Maize___Healthy": _entry(
        "This maize leaf looks healthy.",
        [
            "No disease treatment is indicated from this photo.",
            "Keep scouting the ear leaf, which matters most for yield.",
        ],
        [
            "Check again after humid weather.",
            "Record the hybrid so healthy and diseased scans stay comparable.",
            "Keep nitrogen balanced rather than very high.",
        ],
    ),
    "Rice___Bacterial_blight": _entry(
        "Bacterial blight causes water-soaked streaks that turn yellow to grey, often from the leaf tip or edge. There is no curative spray once the leaf is infected.",
        [
            "Drain or avoid standing contaminated water moving from infected plots into healthy ones.",
            "Do not add extra nitrogen to a field that is already showing blight. It makes symptoms worse.",
            "Remove heavily infected straw after harvest instead of leaving it in the water.",
        ],
        [
            "Plant resistant varieties known to work in your district.",
            "Use clean seed and balanced fertilizer, not excess nitrogen.",
            "Keep nursery beds separate from infected fields.",
        ],
    ),
    "Rice___Blast": _entry(
        "Rice blast makes diamond-shaped or eye-shaped spots with grey centers and brown margins. Neck blast near flowering is the most damaging form.",
        [
            "If spots are spreading near booting or flowering, ask a local officer about a fungicide timing. Neck blast needs a fast decision.",
            "Reduce nitrogen splits if the crop is overly lush.",
            "Keep the field from staying overly dry then suddenly flooded. Stress favors blast.",
        ],
        [
            "Use a blast-resistant variety suited to your season.",
            "Avoid excess nitrogen and very dense seed rates.",
            "Clear infected straw that can carry the fungus into the next crop.",
        ],
    ),
    "Rice___Brown_spot": _entry(
        "Brown spot makes many small oval brown lesions. It is often worse when the crop is short of potassium or other nutrients, or under drought.",
        [
            "Check soil nutrition, especially potassium, before spending money on a fungicide.",
            "Keep moisture even. Drought-stressed rice shows more brown spot.",
            "A fungicide is secondary and only if an advisor confirms the disease is limiting the crop.",
        ],
        [
            "Use clean seed. Seed can carry brown spot.",
            "Balance fertilizer, including potassium, based on a soil test if you can get one.",
            "Resistant varieties help where brown spot returns every season.",
        ],
    ),
    "Rice___Tungro": _entry(
        "Tungro is a virus spread by green leafhoppers. Plants are stunted and leaves turn yellow to orange. Spraying the leaf does not cure the virus.",
        [
            "Rogue out infected plants early, especially in the nursery and the first weeks after transplanting.",
            "Control green leafhoppers if an officer confirms they are present. Killing hoppers protects other plants. It does not heal this one.",
            "Do not replant with seed taken from a badly affected field.",
        ],
        [
            "Use tungro-resistant varieties recommended locally.",
            "Keep a leafhopper-free nursery. Infection at seedling stage hurts most.",
            "Plow in or remove stubble and weeds that shelter leafhoppers between seasons.",
        ],
    ),
}


def lookup_advice(label: str) -> Advice:
    if label in ADVICE:
        return ADVICE[label]
    crop, _, disease = label.partition("___")
    pretty = disease.replace("_", " ") or "this condition"
    return _entry(
        f"No written advisory card is stored for {crop} {pretty} yet.",
        [
            "Compare the photo with a local extension leaflet before treating.",
            "Remove only leaves you are sure are infected, and keep the plant's green area.",
        ],
        _COMMON_PREVENTION,
    )


def split_label(label: str) -> tuple[str, str]:
    """Turn 'Tomato___Early_blight' into ('Tomato', 'Early blight')."""
    crop, _, disease = label.partition("___")
    if crop == "Corn":
        crop = "Maize"
    pretty = disease.replace("_", " ").strip()
    if pretty.lower() == "healthy":
        pretty = "Healthy"
    return crop or "Unknown", pretty or "Unknown"

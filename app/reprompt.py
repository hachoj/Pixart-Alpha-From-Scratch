import functools
import random

import torch
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

import lucky_lists as ll
import lucky_subjects as ls
import lucky_poses as lp
from prompts import (
    RECAPTION_PROMPT_STAGE_2,
    RECAPTION_PROMPT_STAGE_3,
    RECAPTION_PROMPT_STAGE_45,
    STYLE_CHANGE_PROMPT,
    SIMPLIFY_PROMPT,
    CONTINUITY_PROMPT,
    GENERATE_LUCKY,
)

MODEL_NAME = "Qwen/Qwen3-VL-8B-Instruct"

RANDOM_ENVIRONMENTS = ll.RANDOM_ENVIRONMENTS
RANDOM_ARTSTYLES = ll.RANDOM_ARTSTYLES
RANDOM_POSES = lp.RANDOM_POSES
RANDOM_FRAMES_HUMANOID = lp.RANDOM_FRAMES_HUMANOID
RANDOM_FRAMES_NON_HUMANOID = lp.RANDOM_FRAMES_NON_HUMANOID
OUTFIT_FITS = ll.OUTFIT_FITS
OUTFIT_STYLES = ll.OUTFIT_STYLES
OUTFIT_MATERIALS = ll.OUTFIT_MATERIALS
OUTFIT_COLORS = ll.OUTFIT_COLORS
OUTFIT_PATTERNS = ll.OUTFIT_PATTERNS
OUTFIT_ACCESSORIES = ll.OUTFIT_ACCESSORIES
OUTFIT_FULL_LOOKS_FEM = ll.OUTFIT_FULL_LOOKS_FEM
OUTFIT_FULL_LOOKS_MASC = ll.OUTFIT_FULL_LOOKS_MASC
OUTFIT_FULL_LOOKS_NEUTRAL = ll.OUTFIT_FULL_LOOKS_NEUTRAL
OUTFIT_FULL_LOOKS_YOUNG = ll.OUTFIT_FULL_LOOKS_YOUNG
SAFE_OUTFIT_FITS = ll.SAFE_OUTFIT_FITS
SAFE_OUTFIT_STYLES = ll.SAFE_OUTFIT_STYLES
SAFE_OUTFIT_MATERIALS = ll.SAFE_OUTFIT_MATERIALS
SAFE_OUTFIT_COLORS = ll.SAFE_OUTFIT_COLORS
SAFE_OUTFIT_PATTERNS = ll.SAFE_OUTFIT_PATTERNS
SAFE_OUTFIT_ACCESSORIES = ll.SAFE_OUTFIT_ACCESSORIES

SUBJECTS_PEOPLE_BODY_TYPES_FEM = ls.SUBJECTS_PEOPLE_BODY_TYPES_FEM
SUBJECTS_PEOPLE_BODY_TYPES_MASC = ls.SUBJECTS_PEOPLE_BODY_TYPES_MASC
SUBJECTS_PEOPLE_BODY_TYPES_OTHER = ls.SUBJECTS_PEOPLE_BODY_TYPES_OTHER
SUBJECTS_PEOPLE_AGE = ls.SUBJECTS_PEOPLE_AGE
SUBJECTS_PEOPLE_DEMOGRAPHICS_FEM = ls.SUBJECTS_PEOPLE_DEMOGRAPHICS_FEM
SUBJECTS_PEOPLE_DEMOGRAPHICS_MASC = ls.SUBJECTS_PEOPLE_DEMOGRAPHICS_MASC
SUBJECTS_PEOPLE_DEMOGRAPHICS_OTHER = ls.SUBJECTS_PEOPLE_DEMOGRAPHICS_OTHER
SUBJECTS_PEOPLE_PROFESSIONS_FEM = ls.SUBJECTS_PEOPLE_PROFESSIONS_FEM
SUBJECTS_PEOPLE_PROFESSIONS_MASC = ls.SUBJECTS_PEOPLE_PROFESSIONS_MASC
SUBJECTS_PEOPLE_PROFESSIONS_OTHER = ls.SUBJECTS_PEOPLE_PROFESSIONS_OTHER
SUBJECTS_PEOPLE_HISTORICAL_FEM = ls.SUBJECTS_PEOPLE_HISTORICAL_FEM
SUBJECTS_PEOPLE_HISTORICAL_MASC = ls.SUBJECTS_PEOPLE_HISTORICAL_MASC
SUBJECTS_PEOPLE_HISTORICAL_OTHER = ls.SUBJECTS_PEOPLE_HISTORICAL_OTHER
SUBJECTS_PEOPLE_FANTASY_SCIFI_FEM = ls.SUBJECTS_PEOPLE_FANTASY_SCIFI_FEM
SUBJECTS_PEOPLE_FANTASY_SCIFI_MASC = ls.SUBJECTS_PEOPLE_FANTASY_SCIFI_MASC
SUBJECTS_PEOPLE_FANTASY_SCIFI_OTHER = ls.SUBJECTS_PEOPLE_FANTASY_SCIFI_OTHER
SUBJECTS_PEOPLE_CULTURAL_FEM = ls.SUBJECTS_PEOPLE_CULTURAL_FEM
SUBJECTS_PEOPLE_CULTURAL_MASC = ls.SUBJECTS_PEOPLE_CULTURAL_MASC
SUBJECTS_PEOPLE_CULTURAL_OTHER = ls.SUBJECTS_PEOPLE_CULTURAL_OTHER
SUBJECTS_PEOPLE_RELATIONSHIPS = ls.SUBJECTS_PEOPLE_RELATIONSHIPS
SUBJECTS_IP_CHARACTERS_FEM = ls.SUBJECTS_IP_CHARACTERS_FEM
SUBJECTS_IP_CHARACTERS_MASC = ls.SUBJECTS_IP_CHARACTERS_MASC
SUBJECTS_IP_CHARACTERS_OTHER = ls.SUBJECTS_IP_CHARACTERS_OTHER
SUBJECTS_FANTASY_RACES_FEM = ls.SUBJECTS_FANTASY_RACES_FEM
SUBJECTS_FANTASY_RACES_MASC = ls.SUBJECTS_FANTASY_RACES_MASC
SUBJECTS_FANTASY_RACES_OTHER = ls.SUBJECTS_FANTASY_RACES_OTHER
SUBJECTS_MYTH_CREATURES = ls.SUBJECTS_MYTH_CREATURES
SUBJECTS_ANIMALS_MAMMALS = ls.SUBJECTS_ANIMALS_MAMMALS
SUBJECTS_ANIMALS_REPTILES_AMPHIBIANS = ls.SUBJECTS_ANIMALS_REPTILES_AMPHIBIANS
SUBJECTS_ANIMALS_BIRDS = ls.SUBJECTS_ANIMALS_BIRDS
SUBJECTS_ANIMALS_AQUATIC = ls.SUBJECTS_ANIMALS_AQUATIC
SUBJECTS_ANIMALS_INSECTS_ARACHNIDS = ls.SUBJECTS_ANIMALS_INSECTS_ARACHNIDS
SUBJECTS_VEHICLES_MACHINES = ls.SUBJECTS_VEHICLES_MACHINES
SUBJECTS_ARCHITECTURE_STRUCTURES = ls.SUBJECTS_ARCHITECTURE_STRUCTURES
SUBJECTS_NATURAL_FORMATIONS = ls.SUBJECTS_NATURAL_FORMATIONS
SUBJECTS_PLANTS_FLORA = ls.SUBJECTS_PLANTS_FLORA
SUBJECTS_OBJECTS_TECH = ls.SUBJECTS_OBJECTS_TECH
SUBJECTS_OBJECTS_WEAPONS = ls.SUBJECTS_OBJECTS_WEAPONS
SUBJECTS_OBJECTS_MUSICAL = ls.SUBJECTS_OBJECTS_MUSICAL
SUBJECTS_OBJECTS_EVERYDAY = ls.SUBJECTS_OBJECTS_EVERYDAY
SUBJECTS_ABSTRACT_SURREAL = ls.SUBJECTS_ABSTRACT_SURREAL
SUBJECTS_ATMOSPHERIC_PHENOMENA = ls.SUBJECTS_ATMOSPHERIC_PHENOMENA
SUBJECTS_FOOD_CUISINE = ls.SUBJECTS_FOOD_CUISINE
SUBJECTS_ABSTRACT_ATMOSPHERIC = ls.SUBJECTS_ABSTRACT_ATMOSPHERIC
SUBJECTS_OBJECTS_ALL = ls.SUBJECTS_OBJECTS_ALL
SUBJECTS_NATURE_ALL = ls.SUBJECTS_NATURE_ALL
SUBJECTS_ANIMALS_MYTH = ls.SUBJECTS_ANIMALS_MYTH
SUBJECTS_ANIMALS_REAL = ls.SUBJECTS_ANIMALS_REAL
SUBJECT_LISTS_FEM = ls.SUBJECT_LISTS_FEM
SUBJECT_LISTS_MASC = ls.SUBJECT_LISTS_MASC
SUBJECT_LISTS_OTHER = ls.SUBJECT_LISTS_OTHER
SUBJECT_LISTS_NON_HUMANOID = ls.SUBJECT_LISTS_NON_HUMANOID

RANDOM_SUBJECTS_FEM = (
    SUBJECTS_PEOPLE_BODY_TYPES_FEM
    + SUBJECTS_PEOPLE_DEMOGRAPHICS_FEM
    + SUBJECTS_PEOPLE_PROFESSIONS_FEM
    + SUBJECTS_PEOPLE_HISTORICAL_FEM
    + SUBJECTS_PEOPLE_FANTASY_SCIFI_FEM
    + SUBJECTS_PEOPLE_CULTURAL_FEM
    + SUBJECTS_IP_CHARACTERS_FEM
    + SUBJECTS_FANTASY_RACES_FEM
)
RANDOM_SUBJECTS_MASC = (
    SUBJECTS_PEOPLE_BODY_TYPES_MASC
    + SUBJECTS_PEOPLE_DEMOGRAPHICS_MASC
    + SUBJECTS_PEOPLE_PROFESSIONS_MASC
    + SUBJECTS_PEOPLE_HISTORICAL_MASC
    + SUBJECTS_PEOPLE_FANTASY_SCIFI_MASC
    + SUBJECTS_PEOPLE_CULTURAL_MASC
    + SUBJECTS_IP_CHARACTERS_MASC
    + SUBJECTS_FANTASY_RACES_MASC
)
RANDOM_SUBJECTS_OTHER = (
    SUBJECTS_PEOPLE_BODY_TYPES_OTHER
    + SUBJECTS_PEOPLE_AGE
    + SUBJECTS_PEOPLE_DEMOGRAPHICS_OTHER
    + SUBJECTS_PEOPLE_PROFESSIONS_OTHER
    + SUBJECTS_PEOPLE_HISTORICAL_OTHER
    + SUBJECTS_PEOPLE_FANTASY_SCIFI_OTHER
    + SUBJECTS_PEOPLE_CULTURAL_OTHER
    + SUBJECTS_PEOPLE_RELATIONSHIPS
    + SUBJECTS_IP_CHARACTERS_OTHER
    + SUBJECTS_FANTASY_RACES_OTHER
    + SUBJECTS_MYTH_CREATURES
    + SUBJECTS_ANIMALS_MAMMALS
    + SUBJECTS_ANIMALS_REPTILES_AMPHIBIANS
    + SUBJECTS_ANIMALS_BIRDS
    + SUBJECTS_ANIMALS_AQUATIC
    + SUBJECTS_ANIMALS_INSECTS_ARACHNIDS
    + SUBJECTS_VEHICLES_MACHINES
    + SUBJECTS_ARCHITECTURE_STRUCTURES
    + SUBJECTS_NATURAL_FORMATIONS
    + SUBJECTS_PLANTS_FLORA
    + SUBJECTS_OBJECTS_TECH
    + SUBJECTS_OBJECTS_WEAPONS
    + SUBJECTS_OBJECTS_MUSICAL
    + SUBJECTS_OBJECTS_EVERYDAY
    + SUBJECTS_ABSTRACT_SURREAL
    + SUBJECTS_ATMOSPHERIC_PHENOMENA
    + SUBJECTS_FOOD_CUISINE
)
RANDOM_SUBJECTS_ALL = RANDOM_SUBJECTS_FEM + RANDOM_SUBJECTS_MASC + RANDOM_SUBJECTS_OTHER
RANDOM_SUBJECTS = RANDOM_SUBJECTS_ALL

SUBJECTS_OUTFIT_ALWAYS = (
    SUBJECTS_PEOPLE_BODY_TYPES_FEM
    + SUBJECTS_PEOPLE_BODY_TYPES_MASC
    + SUBJECTS_PEOPLE_BODY_TYPES_OTHER
    + SUBJECTS_PEOPLE_AGE
    + SUBJECTS_PEOPLE_DEMOGRAPHICS_FEM
    + SUBJECTS_PEOPLE_DEMOGRAPHICS_MASC
    + SUBJECTS_PEOPLE_DEMOGRAPHICS_OTHER
    + SUBJECTS_PEOPLE_RELATIONSHIPS
)
SUBJECTS_OUTFIT_SOMETIMES = (
    SUBJECTS_PEOPLE_PROFESSIONS_FEM
    + SUBJECTS_PEOPLE_PROFESSIONS_MASC
    + SUBJECTS_PEOPLE_PROFESSIONS_OTHER
    + SUBJECTS_PEOPLE_HISTORICAL_FEM
    + SUBJECTS_PEOPLE_HISTORICAL_MASC
    + SUBJECTS_PEOPLE_HISTORICAL_OTHER
    + SUBJECTS_PEOPLE_FANTASY_SCIFI_FEM
    + SUBJECTS_PEOPLE_FANTASY_SCIFI_MASC
    + SUBJECTS_PEOPLE_FANTASY_SCIFI_OTHER
    + SUBJECTS_PEOPLE_CULTURAL_FEM
    + SUBJECTS_PEOPLE_CULTURAL_MASC
    + SUBJECTS_PEOPLE_CULTURAL_OTHER
    + SUBJECTS_ANIMALS_MAMMALS
    + SUBJECTS_ANIMALS_REPTILES_AMPHIBIANS
    + SUBJECTS_ANIMALS_BIRDS
    + SUBJECTS_ANIMALS_AQUATIC
    + SUBJECTS_ANIMALS_INSECTS_ARACHNIDS
    + SUBJECTS_MYTH_CREATURES
    + SUBJECTS_FANTASY_RACES_FEM
    + SUBJECTS_FANTASY_RACES_MASC
    + SUBJECTS_FANTASY_RACES_OTHER
)
SUBJECTS_OUTFIT_RARE = (
    SUBJECTS_IP_CHARACTERS_FEM
    + SUBJECTS_IP_CHARACTERS_MASC
    + SUBJECTS_IP_CHARACTERS_OTHER
    + SUBJECTS_VEHICLES_MACHINES
    + SUBJECTS_ARCHITECTURE_STRUCTURES
    + SUBJECTS_NATURAL_FORMATIONS
    + SUBJECTS_PLANTS_FLORA
    + SUBJECTS_OBJECTS_TECH
    + SUBJECTS_OBJECTS_WEAPONS
    + SUBJECTS_OBJECTS_MUSICAL
    + SUBJECTS_OBJECTS_EVERYDAY
    + SUBJECTS_ABSTRACT_SURREAL
    + SUBJECTS_ATMOSPHERIC_PHENOMENA
    + SUBJECTS_FOOD_CUISINE
)
SUBJECTS_YOUNG = ls.SUBJECTS_YOUNG
SUBJECTS_FEM = RANDOM_SUBJECTS_FEM
SUBJECTS_MASC = RANDOM_SUBJECTS_MASC
HUMANOID_SUBJECTS_ALL = (
    SUBJECTS_PEOPLE_BODY_TYPES_FEM
    + SUBJECTS_PEOPLE_BODY_TYPES_MASC
    + SUBJECTS_PEOPLE_BODY_TYPES_OTHER
    + SUBJECTS_PEOPLE_AGE
    + SUBJECTS_YOUNG
    + SUBJECTS_PEOPLE_DEMOGRAPHICS_FEM
    + SUBJECTS_PEOPLE_DEMOGRAPHICS_MASC
    + SUBJECTS_PEOPLE_DEMOGRAPHICS_OTHER
    + SUBJECTS_PEOPLE_PROFESSIONS_FEM
    + SUBJECTS_PEOPLE_PROFESSIONS_MASC
    + SUBJECTS_PEOPLE_PROFESSIONS_OTHER
    + SUBJECTS_PEOPLE_HISTORICAL_FEM
    + SUBJECTS_PEOPLE_HISTORICAL_MASC
    + SUBJECTS_PEOPLE_HISTORICAL_OTHER
    + SUBJECTS_PEOPLE_FANTASY_SCIFI_FEM
    + SUBJECTS_PEOPLE_FANTASY_SCIFI_MASC
    + SUBJECTS_PEOPLE_FANTASY_SCIFI_OTHER
    + SUBJECTS_PEOPLE_CULTURAL_FEM
    + SUBJECTS_PEOPLE_CULTURAL_MASC
    + SUBJECTS_PEOPLE_CULTURAL_OTHER
    + SUBJECTS_PEOPLE_RELATIONSHIPS
    + SUBJECTS_IP_CHARACTERS_FEM
    + SUBJECTS_IP_CHARACTERS_MASC
    + SUBJECTS_IP_CHARACTERS_OTHER
    + SUBJECTS_FANTASY_RACES_FEM
    + SUBJECTS_FANTASY_RACES_MASC
    + SUBJECTS_FANTASY_RACES_OTHER
)


def _weighted_subject_pick(list_defs):
    weighted = [item for item in list_defs if item.get("items")]
    if not weighted:
        return None
    weights = [max(0, int(item.get("weight", 1))) for item in weighted]
    if not any(weights):
        return None
    picked = random.choices(weighted, weights=weights, k=1)[0]
    items = picked.get("items") or []
    if not items:
        return None
    return random.choice(items), bool(picked.get("humanoid", False))


def pick_random_subject(lucky_subject_gate: str = "all"):
    if lucky_subject_gate == "no_subject":
        return random.choice(SUBJECTS_ABSTRACT_ATMOSPHERIC), False
    if lucky_subject_gate == "abstract":
        return random.choice(SUBJECTS_ABSTRACT_SURREAL), False
    if lucky_subject_gate == "atmospheric":
        return random.choice(SUBJECTS_ATMOSPHERIC_PHENOMENA), False
    if lucky_subject_gate == "objects":
        return random.choice(SUBJECTS_OBJECTS_ALL), False
    if lucky_subject_gate == "objects_tech":
        return random.choice(SUBJECTS_OBJECTS_TECH), False
    if lucky_subject_gate == "objects_weapons":
        return random.choice(SUBJECTS_OBJECTS_WEAPONS), False
    if lucky_subject_gate == "objects_musical":
        return random.choice(SUBJECTS_OBJECTS_MUSICAL), False
    if lucky_subject_gate == "objects_everyday":
        return random.choice(SUBJECTS_OBJECTS_EVERYDAY), False
    if lucky_subject_gate == "animals":
        return random.choice(SUBJECTS_ANIMALS_MYTH), False
    if lucky_subject_gate == "animals_real":
        return random.choice(SUBJECTS_ANIMALS_REAL), False
    if lucky_subject_gate == "animals_myth":
        return random.choice(SUBJECTS_MYTH_CREATURES), False
    if lucky_subject_gate == "food":
        return random.choice(SUBJECTS_FOOD_CUISINE), False
    if lucky_subject_gate == "nature":
        return random.choice(SUBJECTS_NATURE_ALL), False
    if lucky_subject_gate == "nature_formations":
        return random.choice(SUBJECTS_NATURAL_FORMATIONS), False
    if lucky_subject_gate == "nature_plants":
        return random.choice(SUBJECTS_PLANTS_FLORA), False
    if lucky_subject_gate == "ip":
        subject = random.choice(
            SUBJECTS_IP_CHARACTERS_FEM
            + SUBJECTS_IP_CHARACTERS_MASC
            + SUBJECTS_IP_CHARACTERS_OTHER
        )
        return subject, True
    if lucky_subject_gate == "fem":
        list_defs = SUBJECT_LISTS_FEM
    elif lucky_subject_gate == "masc":
        list_defs = SUBJECT_LISTS_MASC
    elif lucky_subject_gate == "other":
        list_defs = SUBJECT_LISTS_OTHER + SUBJECT_LISTS_NON_HUMANOID
    else:
        list_defs = (
            SUBJECT_LISTS_FEM
            + SUBJECT_LISTS_MASC
            + SUBJECT_LISTS_OTHER
            + SUBJECT_LISTS_NON_HUMANOID
        )
    picked = _weighted_subject_pick(list_defs)
    if picked is not None:
        return picked
    if lucky_subject_gate == "fem":
        subject = random.choice(RANDOM_SUBJECTS_FEM)
        return subject, True
    if lucky_subject_gate == "masc":
        subject = random.choice(RANDOM_SUBJECTS_MASC)
        return subject, True
    if lucky_subject_gate == "other":
        subject = random.choice(RANDOM_SUBJECTS_OTHER)
        return subject, subject in HUMANOID_SUBJECTS_ALL
    subject = random.choice(RANDOM_SUBJECTS_ALL)
    return subject, subject in HUMANOID_SUBJECTS_ALL

def _build_layered_outfit(presentation, age_group):
    if age_group == "young":
        parts = [
            random.choice(SAFE_OUTFIT_FITS),
            random.choice(SAFE_OUTFIT_STYLES),
            random.choice(SAFE_OUTFIT_MATERIALS),
            random.choice(SAFE_OUTFIT_COLORS),
        ]
        if random.random() < 0.5:
            parts.append(random.choice(SAFE_OUTFIT_PATTERNS))
        if random.random() < 0.6:
            parts.append(random.choice(SAFE_OUTFIT_ACCESSORIES))
        return "wearing " + ", ".join(parts)
    parts = [
        random.choice(OUTFIT_FITS),
        random.choice(OUTFIT_STYLES),
        random.choice(OUTFIT_MATERIALS),
        random.choice(OUTFIT_COLORS),
    ]
    if random.random() < 0.6:
        parts.append(random.choice(OUTFIT_PATTERNS))
    if random.random() < 0.7:
        parts.append(random.choice(OUTFIT_ACCESSORIES))
    return "wearing " + ", ".join(parts)


def build_outfit(presentation, age_group):
    if age_group == "young":
        if random.random() < 0.6:
            return random.choice(OUTFIT_FULL_LOOKS_YOUNG)
        return _build_layered_outfit(presentation, age_group)
    if random.random() < 0.6:
        if presentation == "fem":
            return random.choice(OUTFIT_FULL_LOOKS_FEM)
        if presentation == "masc":
            return random.choice(OUTFIT_FULL_LOOKS_MASC)
        return random.choice(OUTFIT_FULL_LOOKS_NEUTRAL)
    return _build_layered_outfit(presentation, age_group)

OUTFIT_PROB_ALWAYS = 1.0
OUTFIT_PROB_SOMETIMES = 0.25
OUTFIT_PROB_RARE = 0.001

def _subject_outfit_probability(subject):
    if subject in SUBJECTS_OUTFIT_ALWAYS:
        return OUTFIT_PROB_ALWAYS
    if subject in SUBJECTS_OUTFIT_SOMETIMES:
        return OUTFIT_PROB_SOMETIMES
    if subject in SUBJECTS_OUTFIT_RARE:
        return OUTFIT_PROB_RARE
    return OUTFIT_PROB_RARE


def _subject_presentation(subject):
    if subject in SUBJECTS_FEM:
        return "fem"
    if subject in SUBJECTS_MASC:
        return "masc"
    return "other"


def _subject_age_group(subject):
    if subject in SUBJECTS_YOUNG:
        return "young"
    return "adult"


def build_lucky_subject(subject):
    if not subject:
        return subject
    probability = _subject_outfit_probability(subject)
    if random.random() >= probability:
        return subject
    presentation = _subject_presentation(subject)
    age_group = _subject_age_group(subject)
    outfit = build_outfit(
        "neutral" if presentation == "other" else presentation,
        age_group,
    )
    return f"{subject}, {outfit}"




@functools.lru_cache(maxsize=1)
def _load_model():
    processor = AutoProcessor.from_pretrained(MODEL_NAME, padding_side="left")
    qwen = Qwen3VLForConditionalGeneration.from_pretrained(
        MODEL_NAME,
        dtype=torch.bfloat16,
        # attn_implementation="flash_attention_2",
        device_map="auto",
    )
    return processor, qwen


def _build_style_override_block(artstyle_override: str) -> str:
    if not artstyle_override:
        return ""
    return f"""
                === STYLE OVERRIDE (HIGHEST PRIORITY) ===
                Override artstyle: {artstyle_override}

                This override supersedes ALL other style/medium inferences. Apply it as follows:

                1) STRIP CONTRADICTING DESCRIPTORS
                Remove any terms that conflict with {artstyle_override}:
                - For non-photographic overrides: remove "cinematic realism," "film grain," "photorealistic," "DSLR," "shallow depth of field," "lens flare," "bokeh"
                - For non-digital-art overrides: remove "digital illustration," "rendered," "3D," "CGI," "high-detail fantasy aesthetic"
                - Remove hyper-specific micro-textures incompatible with the medium (e.g., "condensation droplets," "fabric weave," "brushed metal finish" for traditional art styles)
                - For monochromatic styles (Chinese Ink Painting, Line Art, Clay Render, Charcoal): strip ALL color references

                2) MEDIUM-APPROPRIATE LANGUAGE
                Substitute stripped terms with equivalents native to {artstyle_override}:

                - Photorealistic: Emphasize physical accuracy—skin pores, fabric weave, subsurface scattering, accurate specular highlights, camera-specific traits (shallow depth of field, motion blur, lens distortion). Materials described with real-world precision (brushed aluminum, cotton twill, tempered glass). Lighting in photography terms (soft key light, fill, rim, bounce).

                - Cinematic: Widescreen aspect ratio implied, dramatic lighting with strong contrast, color grading (teal-orange, desaturated with selective color pops). Lens effects—anamorphic flare, shallow depth of field, film grain. Framing follows rule of thirds, negative space for tension. Atmospheric haze, volumetric lighting, production design polish.

                - Illustration: Clean, stylized rendering with visible artistic intent—not photoreal, not fully abstracted. Smooth gradients, deliberate color palette, subtle stylization of proportions. Designed composition, appealing shapes, clarity of read. Can range from editorial to children's book depending on context.

                - Anime: Cel-shaded rendering, clean black outlines, flat color fills with minimal gradient. Large expressive eyes, simplified nose/mouth, stylized hair with chunky highlighted sections. Dramatic speed lines for motion, exaggerated expressions. Screen tone gradients for shading, manga-influenced composition.

                - Watercolor: Soft washes, wet-on-wet blending, pigment blooms at edges, visible paper texture, loose brushwork, diffused edges. Colors bleed and pool. White of paper used for highlights. Granulation in pigment settling. Atmospheric and loose rather than precise.

                - Oil Painting: Visible brushstrokes, impasto highlights where paint sits thick, glazed transparent shadows, canvas texture. Rich color mixing, soft edges blended wet-in-wet. Alla prima or layered techniques. Linseed oil sheen on surfaces.

                - 3D Render: CGI aesthetic—smooth, clean geometry, perfect surfaces unless weathering specified. Global illumination, ambient occlusion, subsurface scattering, caustics. Materials have CG precision—plastics, metals, glass with precise reflections/refractions. Studio HDRI lighting or full environment.

                - Pixel Art: Crisp pixel clusters, limited color palette (8-bit/16-bit), dithered gradients for smooth transitions, hard-edged forms. No anti-aliasing—visible pixel stair-stepping on diagonals. Stylized proportions, chunky simplified shapes. Retro game aesthetic.

                - Low Poly: Faceted geometric surfaces, visible polygonal edges, flat shading per face. Limited color palette, often pastel or saturated primaries. No smoothing—hard edges define form. Simplified angular shapes, minimal detail. Early 3D or modern minimalist aesthetic.

                - Line Art: Pure linework, no fills or minimal flat fills. Line weight variation (thick contours, thin details), hatching/cross-hatching for shading. Black on white unless specified. Confident strokes, negative space, clarity of silhouette. Clean and precise or loose and sketchy.

                - Clay Render: Uniform matte gray material on all surfaces—no color, no texture variation. Soft diffused studio lighting, subtle ambient occlusion in crevices. Pure form, volume, silhouette emphasis. Smooth subsurface appearance. Standard 3D sculpt presentation aesthetic.

                - Paper Cutout: Layered flat shapes with visible paper texture, subtle drop shadows between layers. Limited palette, construction paper tones. Hard edges, no gradients within shapes. Collage quality—overlapping planes, visible "cuts." Paper grain, torn edges, craft imperfections.

                - Vector Art: Crisp infinitely scalable edges, no pixels, no texture. Flat color fills, clean bezier curves, geometric precision. Bold shapes, limited palette, often thick outlines. Smooth mathematical gradients. Graphic clarity, shape design, color blocking.

                - Woodcut: Bold black-and-white contrast (or limited colors in reduction print). Visible carved line texture—parallel gouges, irregular blade edges. Strong graphic shapes, simplified forms. Dramatic contrast, folk art quality. Ink pooling, uneven coverage, wood grain showing through.

                - Pop Art: Bold saturated colors—primaries plus hot pink, electric blue. Ben-Day dots, halftone patterns, thick black outlines. Flat fills, minimal shading. Warhol/Lichtenstein aesthetic. High contrast, commercial/advertising feel, graphic repetition, ironic distance.

                - Chinese Ink Painting: Strip ALL color—render entirely in black ink gradations on cream/ivory/aged yellow rice paper. Sparse, suggestive brushwork. Calligraphic linework, wet-on-dry strokes, ink splatter. Generous negative space. Dry brush texture, controlled fine lines, ink pooling where strokes terminate.

                - Comic Book: Dynamic poses, dramatic foreshortening, action lines for motion. Bold black inks, crosshatching for shadow, cel-style coloring (flat fills with simple highlights/shadows). Dramatic angles, close-ups for emphasis. Western superhero or indie style depending on context.

                3) SCENE-MORPHING OVERRIDES
                Some styles require transforming environment, palette, and props—not just rendering. Preserve core subject/pose/action, reshape everything else:

                - Cyberpunk: Inject neon lighting (magenta, cyan, electric blue), rain-slicked surfaces, holographic signage, dense urban verticality. Replace natural materials with synthetic (leather→PVC, wood→corroded metal, glass→holographic panels). Atmospheric haze, lens flares, reflective puddles. Cables, AR overlays, glowing implants.

                - Steampunk: Replace modern/digital with Victorian analog (screens→brass gauges, phones→pocket watches, cars→steam carriages). Materials: brass, copper, worn leather, riveted iron, polished wood. Gears, pipes, steam vents, goggles, corsets, top hats. Warm gas-lamp amber lighting. Industrial Victorian architecture.

                - Surrealist: Impossible juxtapositions, dreamlike atmosphere, uncanny spatial relationships. Photorealistic rendering of impossible subjects—melting objects, floating elements, scale distortions, impossible architecture. Familiar objects in unfamiliar contexts. Dalí/Magritte aesthetics. Precise technique depicting imprecise reality.

                4) POSITIVE EXAMPLE ({artstyle_override} = watercolor)
                Input prompt: "A woman in a silk dress stands by aquarium glass, bioluminescent fish behind her, wet marble floor, rim lighting, cinematic realism with film grain"

                Correct output: "Full-body frame, a slender woman with an average build stands centered, her back to the viewer, hands in pockets. She wears a flowing ivory dress rendered in soft, translucent washes that suggest silk's drape. Towering aquarium panels frame her silhouette, the glass implied through pale blue-green gradients rather than hard edges. Bioluminescent fish appear as loose dabs of luminous pigment—teal, cyan, soft orange—scattered through the watery background. The marble floor is suggested by cool gray washes with subtle wet-on-wet blooms where reflections pool. Rim lighting reads as a soft halo of unpainted paper showing through behind her figure, the white of the page glowing against the surrounding blue-green tones. The palette is dominated by cool aquatic hues with the warm ivory of the dress as focal contrast. Visible paper texture throughout, edges diffused and bleeding softly, pigment pooling in shadow areas. Watercolor on cold-pressed paper, loose and atmospheric."

                5) POSITIVE EXAMPLE ({artstyle_override} = chinese ink painting)
                Input prompt: "A woman in a silk dress stands by aquarium glass, bioluminescent fish behind her, wet marble floor, rim lighting, cinematic realism with film grain"

                Correct output: "Full-body frame, a slender woman rendered in flowing ink brushstrokes stands centered on aged rice paper, her back to the viewer, hands tucked into the folds of her robe. Her garment is suggested by a few fluid, calligraphic strokes—pale gray ink wash implying silk's drape, darker strokes defining the silhouette's edge. Behind her, vertical ink washes of varying dilution suggest towering forms—perhaps screens, perhaps cliffs receding into mist. Fish are rendered as minimal, darting strokes of black ink, their movement implied by trailing wet-brush marks. The ground is negative space—the cream-yellow of the paper itself—with a single horizontal wash suggesting reflection or still water. No color; the entire composition exists in gradations of black ink from near-white wash to dense, saturated black. Generous negative space dominates the upper portion. Visible brushwork throughout—dry brush texture on the figure's hair, wet splatter near the fish, controlled fine lines at the hem. Ink pooling where strokes terminate. Traditional Chinese ink painting on xuan paper, contemplative and sparse."

                6) POSITIVE EXAMPLE ({artstyle_override} = cyberpunk)
                Input prompt: "A woman in a silk dress stands by aquarium glass, bioluminescent fish behind her, wet marble floor, rim lighting, cinematic realism with film grain"

                Correct output: "Full-body frame, a slender woman with an average build stands centered, her back to the viewer, hands in pockets of a sleek synthetic dress—translucent PVC panels over matte black underlayer, faintly glowing circuit traces running through the fabric. Towering glass tanks stretch upward behind her, but these are bio-vats rather than aquariums—genetically modified fish pulse with engineered bioluminescence, their glow casting shifting cyan and magenta light. Holographic advertisement overlays flicker across the tank surfaces, kanji and corporate logos ghosting in the glass. The floor is rain-slicked concrete with embedded LED strips, puddles reflecting neon signage from above. Steam rises from unseen vents. Her silhouette catches harsh rim light from a hovering drone passing overhead. The environment is dense with vertical urban layers—catwalks, cables, distant tower blocks visible through the glass. Atmospheric haze diffuses the light sources. Chromatic aberration at frame edges. High-tech dystopian aesthetic, saturated neon palette dominated by cyan, magenta, and electric blue against deep shadows."

                7) POSITIVE EXAMPLE ({artstyle_override} = pop art)
                Input prompt: "A woman in a silk dress stands by aquarium glass, bioluminescent fish behind her, wet marble floor, rim lighting, cinematic realism with film grain"

                Correct output: "Full-body frame, a slender woman with an average build stands centered, her back to the viewer, hands in pockets. Her dress is rendered in flat hot pink with bold black contour lines, no shading—pure graphic shape. Her hair is solid yellow, chunked into simplified masses. The aquarium behind her is reduced to flat color panels: electric blue for water, black outlines defining the tank edges. Fish are simplified to iconic shapes—orange, cyan, yellow—scattered like graphic elements, each outlined in thick black. The floor is a checkerboard of flat magenta and white, no perspective fade. Ben-Day dots pattern the background water, halftone circles suggesting depth without gradient. The entire image uses maximum six flat colors: hot pink, cyan, yellow, orange, black, white. No subtle shading, no texture—pure Lichtenstein-inspired graphic treatment. Bold, punchy, commercial aesthetic with thick black outlines unifying all elements."

                8) NEGATIVE EXAMPLES (what NOT to produce)
                Wrong for watercolor: "...polished surface streaked with condensation droplets and faint water sheen...cinematic realism with subtle film grain...satin cuffs at the wrists..."
                → Hyper-specific photorealistic descriptors fight the medium.

                Wrong for chinese ink painting: "...bioluminescent fish cast cool blue-green reflections...the marble floor's polished surface..."
                → Color descriptors and modern materials violate monochromatic ink aesthetic.

                Wrong for cyberpunk: "...flowing ivory silk dress...natural coral formations...warm ambient lighting..."
                → Natural/organic materials and warm tones contradict cyberpunk's synthetic, neon-lit aesthetic.

                Wrong for pop art: "...subtle gradients...soft diffused lighting...delicate fabric texture..."
                → Subtlety and texture contradict pop art's flat, bold, graphic nature.

                9) SUBJECT ADAPTATION
                If subjects imply a conflicting style, rewrite to match the override:
                - "anime girl" + oil painting override → "a young woman in the style of classical oil portraiture"
                - "a woman in cinematic lighting" + anime override → "an anime-styled girl with cel-shaded rendering"
                - "modern office worker" + steampunk override → "a Victorian clerk in brass-buttoned waistcoat with pocket watch"
                - "neon-lit cyberpunk hacker" + chinese ink painting override → "a scholar in flowing robes, seated at a wooden desk with ink brushes"
                - "a person in a photo studio" + pixel art override → "a pixelated figure against a flat color background"
                - "realistic portrait" + pop art override → "a bold graphic face with flat color fills and halftone dots"
                """


def _run_reprompt_model(prompt: str, stage: str, seed: int | None) -> str:
    processor, qwen = _load_model()
    if seed is not None:
        random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    messages = [
        [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                ],
            }
        ]
    ]
    inputs = processor.apply_chat_template(  # pyrefly:ignore
        messages,
        add_generation_prompt=True,
        tokenize=True,
        padding=True,
        # truncation=True,
        return_tensors="pt",
        return_dict=True,
    ).to(qwen.device)

    if stage == "generate_lucky":
        gen_params = {
            "temperature": 0.8,
            "top_p": 0.85,
            "top_k": 50,
            "max_new_tokens": 320,
        }
    else:
        gen_params = {
            "temperature": 0.65,
            "top_p": 0.8,
            "top_k": 30,
            "max_new_tokens": 320,
        }

    with torch.inference_mode():
        generated_ids = qwen.generate(
            **inputs,
            do_sample=True,
            **gen_params,
        )

    generated_ids_trimmed = [
        out_ids[len(in_ids) :]
        for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]
    output_text = processor.batch_decode(  # pyrefly:ignore
        generated_ids_trimmed,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )
    return output_text[0].strip()


def apply_style_change(prompt: str, artstyle: str, seed: int | None = None) -> str:
    artstyle_override = (artstyle or "").strip()
    if not artstyle_override:
        return (prompt or "").strip()
    override_block = _build_style_override_block(artstyle_override)
    style_prompt = STYLE_CHANGE_PROMPT.format(override_block=override_block) + (prompt or "").strip() + "\n"
    return _run_reprompt_model(style_prompt, "style_change", seed)

def apply_simplify(prompt: str, seed: int | None = None) -> str:
    raw = (prompt or "").strip()
    if not raw:
        return raw
    simplify_prompt = SIMPLIFY_PROMPT + raw + "\n"
    return _run_reprompt_model(simplify_prompt, "simplify", seed)

def apply_continuity(prompt: str, seed: int | None = None) -> str:
    raw = (prompt or "").strip()
    if not raw:
        return raw
    continuity_prompt = CONTINUITY_PROMPT + raw + "\n"
    return _run_reprompt_model(continuity_prompt, "continuity", seed)


def reprompt(
    prompt: str,
    stage: str,
    subject: str = "",
    environment: str = "",
    outfit: str = "",
    artstyle: str = "",
    pose: str = "",
    frame: str = "",
    seed: int | None = None,
) -> str:
    if stage == "generate_lucky":
        # For generate_lucky, use the template with random subject, environment, and outfit
        outfit_text = f", {outfit}" if outfit else ""
        pose_text = pose or "static composition"
        frame_text = frame or "medium shot"
        prompt = GENERATE_LUCKY.format(
            subject=subject,
            outfit_text=outfit_text,
            pose=pose_text,
            frame=frame_text,
            environment=environment,
            artstyle=artstyle,
        )
    else:
        prompt = (prompt or "").strip()
        if not prompt:
            raise ValueError("Prompt must not be empty.")
        if stage == "stage_2":
            recaption_prompt = RECAPTION_PROMPT_STAGE_2
        elif stage == "stage_3":
            recaption_prompt = RECAPTION_PROMPT_STAGE_3
        elif stage == "stage_45":
            recaption_prompt = RECAPTION_PROMPT_STAGE_45
        else:
            raise ValueError(f"Unknown stage: {stage}")
        artstyle_override = (artstyle or "").strip()
        override_block = _build_style_override_block(artstyle_override)
        if override_block:
            marker = "Output only the expanded caption.\nPrompt: \"\"\""
            if marker in recaption_prompt:
                recaption_prompt = recaption_prompt.replace(
                    marker,
                    f"{override_block}{marker}",
                )
            else:
                recaption_prompt = recaption_prompt + "\n" + override_block
        prompt = recaption_prompt + prompt + "\n"
    return _run_reprompt_model(prompt, stage, seed)


if __name__ == "__main__":
    print(reprompt("A woman stands in a pool while black liquid drips down her face and shoulders; she wears a black dress; people around her hold up cameras and phones; bright sunny light, photorealistic.", stage="stage_45"))
    print("--------------------------------------------------")

    print(reprompt("A glass box bed hangs off a cliff on cables; white sheets and pillows inside; rain and fog around it; a river far below in a misty canyon; cool gray lighting, photorealistic.", stage="stage_45"))
    print("--------------------------------------------------")

    print(reprompt("An anime mermaid pours red wine over herself; long blonde hair with a red ribbon; red bikini top and a red scaled tail; bottles on shelves behind her; warm colorful lighting.", stage="stage_45"))
    print("--------------------------------------------------")

    print(reprompt("A fantasy woman with white hair and tiger ears wears silver armor with a fur collar; she holds a glowing blue sword; a white tiger stands beside her; misty forest background, cool blue lighting, digital art.", stage="stage_45"))
    print("--------------------------------------------------")

    print(reprompt("A muscular shark-headed warrior holds a huge sword; open mouth with sharp teeth; blue background; dramatic lighting, photorealistic 3D render.", stage="stage_45"))
    print("--------------------------------------------------")

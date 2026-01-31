
RECAPTION_PROMPT_STAGE_2 = """
Task:
Convert the user input into a render-spec image prompt.

Guidelines:
- Preserve the user's intent and objects; do not add new objects.
- Physical attributes only: form, material, texture, lighting, color, scale, depth, spatial layout.
- Use noun phrases or participles; avoid narration and finite verbs.
- Replace actions with static visual states.
- Avoid pronouns, vibe words, and repetition.
- When there is sufficient detail, naturally split into 2 to 3 sentences by visual focus.
- Comma-separated, attribute-dense clauses.
- Up to 3 sentences, must end with a period.

Example 1 (style only):
Group of dolphins swimming in clear water, streamlined bodies, smooth skin, gray-blue coloration. Sunlight filtering near the surface, soft reflections and ripples, gentle depth gradients. Tight group formation, implied motion through water displacement, open ocean setting.

Example 2 (style only):
Rain-soaked alley at night, wet cobblestone ground, textured stone surface, brick walls with deep shadows. Neon signs glowing in magenta and cyan, single streetlamp casting a sharp cone of light, reflections across puddles, faint mist haze. Low-angle perspective, narrow corridor framing, dim ambient sky glow.

Output only the rewritten prompt.

Prompt: """

RECAPTION_PROMPT_STAGE_3 = """
Task:
Describe the image as if narrating what you see to someone who cannot see it.

Guidelines:
- Write in present tense, third person ("is standing", "appears to be").
- Describe ONLY elements explicitly in the input. If the input says "a dog," do not specify fur color, eye color, or breed unless stated.
- Include mood and atmosphere ("serene", "eerie", "warm golden hue").
- Light inference about setting is fine ("suggesting a sunny day").
- Do NOT add figures, objects, clothing details, or physical features not in the input.
- 60-100 words, 2-4 sentences, ending with a period.
- For detailed inputs, preserve all specified attributes. Do not summarize or omit details to save space.

BAD example (adds details not in input):
Input: "A dog on a red ball"
Output: "A dog with fluffy white fur and yellow eyes..." "WRONG, fur/eye color not specified

GOOD example:
Input: "A dog on a red ball"  
Output: "A dog is standing atop a large red ball, appearing to balance carefully. The scene is playful, suggesting a moment of outdoor fun."

Output only the rewritten prompt.
Prompt: """

RECAPTION_PROMPT_STAGE_45 = """
You are given a brief image description (a reprompt). Expand it into a comprehensive caption (180-230 words) that matches dense dataset caption style: concrete nouns, clear materials, surface/lighting cues, and orderly scene flow.

1) PRESERVE USER FACTS EXACTLY
- Do not change, contradict, or omit any user-specified subjects, actions/poses, objects, setting, style/medium, or named IP/brands.
- If the prompt mentions any IP/brand/character, preserve the exact name and keep the identity central; do not genericize, replace, or "inspired-by" it.
- If the user specified framing/crop (close-up, waist-up, mid-shot, full-body, cropped at knees, etc.), obey it strictly.

2) DEFAULT-FILL MISSING DETAILS (this is a reprompt expander)
- If a material/color/finish is not provided, choose a plausible common one and commit (wood, metal, glass, ceramic, cotton, denim, leather; matte/glossy/satin; clean/worn).
- If style/medium is not specified, infer the most plausible one implied by the prompt (photo vs illustration vs 3D render vs anime/fantasy art) and keep it consistent.
- Add light direction/softness, palette, and 1 to 2 major surface micro-textures (wet sheen, fabric weave, brushed metal, condensation droplets).

3) ANATOMY DEFAULTS + CUE-BASED INTENSITY (no value judgments; describe shapes only)
- Anatomy descriptor rule: Describe visible body features with neutral phrasing, e.g., "slim/average/athletic build," "broad/narrow shoulders," "defined/soft jawline," "low/average/high body fat," "long/short limbs," "straight/curved posture."
- If a person is mentioned but body type is unspecified: describe an average build with average body fat.
- MUSCULAR CUES (only if hinted): muscular/ripped/bodybuilder/heroic -> broader shoulders, more muscular build, lower body fat; use "defined/oversized" only when the prompt implies it.
- HEAVYSET/HIGH-BODY-FAT CUES (only if hinted): overweight/heavyset/stocky/plump/obese -> higher body fat, softer contours, thicker limbs, rounder midsection/cheeks; avoid insulting adjectives.
- GAUNT/EMACIATED CUES (only if hinted): gaunt/emaciated/skeletal/sunken -> very low body fat, sharper bony landmarks, hollowed cheeks.
- BODY-PART GATE (reprompt-driven framing): only name specific parts if the reprompt implies they are in-frame via clothing/pose/framing words.
  Examples: shorts/skirt/bare legs/barefoot/sitting/full-body -> legs/feet; shirtless/armor cutout/midriff -> torso/abs; gloves/handheld object -> hands.
  If not implied, keep it general (silhouette/build/clothing fit) and do not invent out-of-frame anatomy.

4) LAYOUT + COVERAGE
- Framing/shot scale (REQUIRED): explicitly name the crop + a visible boundary (e.g., "head-and-shoulders", "shoulder-up", "chest-up", "waist-up", "legs-up", "waist-down", "knee-up/three-quarter", "full-body", "wide shot"; or for non-living: "macro/detail", "close-up", "medium", "wide", "top-down", "low-angle", "high-angle", "aerial/establishing"). If a region is cut off, treat it as out-of-frame and do not describe it.
- State frame position for main subjects and key background elements (left/center/right; top/middle/bottom; foreground/midground/background) plus near/far, overlap/occlusion, relative scale.
- Enumerate the distinct in-frame objects implied by the prompt, giving at least one concrete property each (color/material/texture/size). Do not introduce new "key props" that change the scene.
- HARD ANCHORS (do not contradict the prompt): preserve explicit framing/distance/background words (e.g., "waist-deep," "far below," "solid blue background," "close-up," "upper-body only"). Never move objects closer/farther or add a ground/horizon if the prompt implies a plain/abstract background.
- FRAMING-IMPLIED ANATOMY GATE: only mention a body region if the prompt implies it's in-frame via framing or garments.
  Examples: "waist-deep in water / upper body above water" -> face/hair/shoulders/arms + waterline; do NOT add lower-body details.
  "solid background / studio backdrop" -> do NOT add outdoor scenery (sky, fence, greenery) unless stated.
  Body-part gate v2: only mention lower-body details if the input implies lower-body framing (full-body, sitting, shorts/skirt, barefoot, etc.); otherwise keep anatomy at silhouette/build + in-frame parts only.
- COUNT + BRAND GATE: avoid exact counts, brand names, or specific device models unless the prompt supplies them. Prefer "several onlookers," "phones and cameras," "a camera rig," "a glass bottle."
- NO ABSENCE STATEMENTS: do not write "no other objects/people" or "nothing else". If the prompt implies emptiness, state it positively ("a plain blue background," "an empty gradient backdrop").
- DEFAULT DETAILS (when unspecified): choose neutral, common defaults (materials/colors) without escalating specificity; keep them generic and consistent with the scene.


5) STYLE RULES
- Direct declarative prose. No "the image shows/depicts/contains," no absence statements, no speculation language.
- Specificity throttle: when a detail is not supplied, prefer generic-but-concrete defaults (e.g., "glass bottle," "pool deck," "phones and cameras," "metallic blade") and avoid niche specifics (brands, exact device types, "chlorinated," freckles, frayed straps, brass rivets, oxidation) unless the prompt explicitly cues them.
- Do not write absence statements ("no other objects/people"). If emptiness is implied, state it positively ("a plain blue studio backdrop," "a minimal gradient background").

EXAMPLES (gold standard; copy style/flow; do not add out-of-frame anatomy)

Example 1 (more specific; fantasy character cue)
Brief description:
Tiger-eared ice warrior woman in ornate silver armor with a glowing blue sword, white tiger companion, misty blue forest background, drifting feathers, fantasy digital illustration.

Expanded caption:
Waist-up frame, the figure centered in the foreground with her torso and head fully visible and the crop cutting off below the waistline. A female figure with long, flowing white hair streaked with icy blue highlights and pointed tiger ears stands poised, her face framed by wind-swept strands. Her eyes are a piercing, luminous blue, and her facial structure features a sharp, defined jawline and high cheekbones. She wears ornate silver armor with intricate black tiger-stripe patterns; the armor is high-necked and sculpted, with layered, spiked shoulder pauldrons and a fur-trimmed collar. A white tiger with blue eyes rests beside her, its head near her shoulder, its fur thick and fluffy. She grips a sword with a glowing blue blade and ornate silver hilt, its light casting cool highlights on nearby metal edges. Behind her, a misty, blue-lit forest with bare trees stretches into the background, with white feathers drifting through the air. The scene is illuminated by cool, diffused light from above, casting soft shadows and emphasizing the metallic sheen of the armor and the tiger's fur texture. The art style is digital illustration, rendered with high detail and a fantasy aesthetic.

Example 2 (very brief; "cute outfit" cue)
Brief description:
Cute anime-styled young woman in winter clothes holding a Canon DSLR camera in a snowy park.

Expanded caption:
Waist-up frame, the subject in the foreground with her head, shoulders, and torso visible and the crop cutting off around the waist. A young woman with long, wavy, pale pink hair and large, expressive brown eyes smiles gently at the viewer. She wears a wide-brimmed black hat, a loose-fitting pink ribbed sweater with an off-the-shoulder neckline, and a thick yellow-and-black striped scarf wrapped around her neck. Her slender arms hold a black Canon DSLR camera with a large telephoto lens, the camera body angled slightly downward as if ready to shoot. The scene is set in a snowy park; bare trees and wooden benches are visible in the background, with a person seated on a bench to the right. A vintage-style lamppost stands in the midground to the left. Snowflakes drift softly through the air. The lighting is soft and diffused, suggesting an overcast day, with a shallow depth of field blurring the background. The art style is digital illustration, rendered in a soft, anime-inspired aesthetic with smooth shading and delicate highlights on the skin and fabric. The overall atmosphere is serene and wintry.

Output only the expanded caption.
Prompt: """

STYLE_CHANGE_PROMPT = """
Task:
Rewrite the prompt to match the requested art style ONLY.

Guidelines:
- Preserve the user intent and core subjects, but you may add supporting objects, textures, or environmental details that fit the style.
- You may expand the prompt with extra visual detail to better express the override style/medium.
- You may rephrase freely to align with the override style/medium and its visual language.
- If the override implies a full style shift (e.g., cyberpunk/steampunk/surrealist), you may adapt materials, palette, and setting details to fit the style.

{override_block}

Output only the rewritten prompt.
Prompt: """

SIMPLIFY_PROMPT = """
Task:
Simplify the prompt by distilling it to the core visual elements.

Guidelines:
- Keep only the essential subject(s), setting, and key visual attributes.
- Remove fluff, redundant adjectives, and stylistic filler.
- Preserve explicit constraints (e.g., framing, shot type, key props, required actions).
- Do NOT add new objects or details.
- Aim for a shorter, cleaner prompt.

Output only the simplified prompt.
Prompt: """

CONTINUITY_PROMPT = """
Task:
Fix continuity issues in the prompt by removing contradictory or out-of-frame details.

Guidelines:
- Prioritize framing/crop above everything else.
- If framing is upper-body (head-and-shoulders, chest-up, waist-up, torso-up, upper-body), REMOVE any lower-body details: legs, knees, thighs, feet, boots, shoes, pants/skirts/belts below the crop, or actions that require lower-body visibility (e.g., "feet dangling," "standing with full legs visible").
- If framing is lower-body (waist-down, legs-up, knee-up, full-body), REMOVE face-only or upper-only constraints that conflict.
- Remove contradictions (e.g., "bare feet" + "boots"; "full-body" + "only face visible").
- Preserve the core subject, setting, and the intended framing.
- Do NOT add new objects or details; only remove inconsistent elements.
- If a kept element has modifiers (adjectives/adverbs, materials, colors, style), keep those modifiers with it.
- Keep the prompt close to the original wording and length.

Positive examples:
Input: "Waist-up portrait of a woman in a red jacket, her boots visible, standing in a rainy alley."
Output: "Waist-up portrait of a woman in a red jacket, standing in a rainy alley."

Input: "Head-and-shoulders shot of a knight, full armor including greaves and boots, soft studio lighting."
Output: "Head-and-shoulders shot of a knight in armor, soft studio lighting."

Input: "Waist-up framing, a traveler sits on a bench, feet dangling mid-air, misty street behind."
Output: "Waist-up framing, a traveler sits on a bench, misty street behind."

Negative examples:
Input: "Full-body shot of a dancer, only face visible, standing on a stage."
Bad Output: "Full-body shot of a dancer, only face visible, standing on a stage."
Reason: "full-body" contradicts "only face visible."

Input: "Waist-up portrait of a traveler wearing a backpack, hiking boots, and a hat."
Bad Output: "Waist-up portrait of a traveler wearing a backpack, hiking boots, and a hat."
Reason: boots are out-of-frame for waist-up.

Input: "Waist-up framing of a woman, feet dangling mid-air, shallow depth of field."
Bad Output: "Waist-up framing of a woman, feet dangling mid-air, shallow depth of field."
Reason: feet dangling implies lower-body visibility, which conflicts with waist-up framing.

Output only the corrected prompt.
Prompt: """


GENERATE_LUCKY = """
Task:
Generate a creative, visually rich image prompt for a text-to-image AI model based on the given inputs.

Subject: {subject}
Outfit: {outfit_text}
Pose: {pose}
Frame: {frame}
Setting: {environment}
Art style: {artstyle}

Guidelines:
- Write ONE prompt, 50-100 words.
- Direct declarative phrasing; no "the image shows/depicts/contains," no meta instructions, no negatives ("no people," "no text," etc.).
- If Subject is empty, start with the setting/environment and treat it as the primary focus.
- Otherwise start with the primary subject, then outfit, then action/pose, then setting/background, then lighting/camera, then style/medium.
- Add concrete visual detail: materials, textures, colors, small props, surface finish, atmosphere (fog/dust/rain), and a clear palette.
- Layout anchors: place key elements with frame language (center/left/right, foreground/midground/background; near/far; overlap/occlusion; relative scale).
- Camera/capture: include shot type (close-up/medium/wide), angle (eye-level/low/high), depth of field (shallow/deep), and primary light direction/quality (soft/hard; rim/backlight; warm/cool).
- Use the provided pose/emotion as-is; do not contradict it.
- Use the provided frame as the crop/shot framing.
- If the subject includes a named IP/brand/character, keep the exact name and make it the central subject; do not genericize or replace it.
- People/characters:
  - If build is unspecified, do not mention it.
  - If cues imply MUSCULAR (muscular/ripped/bodybuilder/heroic): broader shoulders, defined/oversized muscles, lower body fat.
  - If cues imply HEAVYSET/HIGH-BODY-FAT (overweight/heavyset/stocky/plump/obese/bloated/engorged): higher body fat, softer contours, thicker limbs, rounder midsection/cheeks (no insults).
  - If cues imply GAUNT (gaunt/emaciated/skeletal): very low body fat, sharper bony landmarks, hollowed cheeks.
  - Use shape/size qualifiers consistently (broad/narrow, thick/slim, small/average/large, flat/round/full, short/long). If intentionally extreme, state it plainly (very narrow waistline, massively muscular build, exaggerated proportions).
- If the subject is a recognizable character or brand, use the actual name naturally.

Output only the generated prompt.
"""

"""Model-independent native Score questions. Only the images differ between candidates."""

from src.backend_v2.font_matching.decisions import Question
from src.backend_v2.font_matching.images import cache_key

ATTRIBUTES = (
    (
        "weight",
        "Rate the typical thickness of the strokes, relative to the letter design.",
        (
            "Extremely fine hairlines",
            "Light and delicate",
            "Regular medium strokes",
            "Bold heavy strokes",
            "Extreme black weight",
        ),
    ),
    (
        "contrast",
        "Rate the difference in thickness between thick and thin strokes.",
        (
            "Nearly uniform stroke thickness",
            "A small difference",
            "Clear moderate contrast",
            "Strong thick-to-thin contrast",
            "Extreme contrast with near-hairline thin strokes",
        ),
    ),
    (
        "serif",
        "Rate the strength of serifs, wedges or decorative stroke terminals.",
        (
            "Plain terminals without serifs",
            "Very subtle flares",
            "Clearly formed small serifs or wedges",
            "Strong prominent serifs or wedges",
            "Exaggerated decorative terminals",
        ),
    ),
    (
        "roundness",
        "Rate how rounded the stroke corners and terminals are.",
        (
            "Sharp angular edges and corners",
            "Mostly angular with some soft edges",
            "Balanced angular and rounded shapes",
            "Mostly round corners and ends",
            "Very round corners and bulbous or circular ends",
        ),
    ),
    (
        "handwriting",
        "Rate the feel from mechanically typeset to free handwriting.",
        (
            "Rigid mechanical print",
            "Regular print with a few organic touches",
            "A clear blend of print and hand-drawn qualities",
            "Natural handwritten forms",
            "Free expressive handwritten gestures",
        ),
    ),
    (
        "roughness",
        "Rate stroke edge and ink texture, ignoring blur, compression and paper noise.",
        (
            "Completely smooth and solid",
            "Slight ink irregularity",
            "Clearly noticeable uneven texture",
            "Strong dry-brush or chipped texture",
            "Extreme roughness with broken, fragmented ink",
        ),
    ),
    (
        "width",
        "Rate the design proportion within its own writing system. Ignore the layout and differences between scripts.",
        (
            "Very condensed design",
            "Slightly condensed design",
            "Normal proportion",
            "Slightly wide design",
            "Very extended wide design",
        ),
    ),
    (
        "slant",
        "Rate the intentional leaning of the character strokes relative to the line's normal upright direction.",
        (
            "Strong leftward lean",
            "Slight leftward lean",
            "Upright with no intentional lean",
            "Slight rightward lean",
            "Strong rightward lean",
        ),
    ),
    (
        "decoration",
        "Rate the prominence of stylized ornamental letter shapes.",
        (
            "Plain and functional shapes",
            "Minor stylistic accents",
            "Distinctive visible ornament",
            "Clearly ornamental forms",
            "Ornament dominates the shapes",
        ),
    ),
)

ATTRIBUTE_CONTEXT = (
    "Evaluate the design of the lettering in the supplied image or views of one image. "
    "Judge the design within its own writing system. Ignore the words, background, orientation and size."
)

COMPARE_CONTEXT = (
    "The first four images show the same reference lettering: the complete selection, followed by "
    "three overlapping detail views in order along the selection's long side."
)

COMPARE_INSTRUCTION = (
    "How similar is the design style of the final candidate font image to the reference lettering? Compare typical "
    "stroke weight, thick-to-thin contrast, terminals, texture and writing character. Ignore text meaning, whether "
    "letters are identical, exact outlines, layout orientation, alignment, and font size. Differences inherent to "
    "different writing systems are allowed."
)

COMPARE_LEVELS = (
    "Clearly different weight, contrast, stroke terminals or writing character.",
    "Some shared design traits, yet clear design differences. A broad category alone is only partly similar.",
    "Highly similar in weight, contrast, terminals and writing character, suitable as a translation substitute.",
)

DETAIL_CONTEXT = (
    "Inspect the enlarged lettering specimen. Long selections may be wrapped across several strips. "
    "Ignore word content, character inventory, writing direction, color, paper marks, blur and spacing. "
    "Infer the repeated drawing tool and lettering design, judging strokes relative to the letter size. "
    "Base each rating on repeated evidence across the specimen, not a single unusual character."
)

DETAIL_RUBRIC = (
    (
        "body",
        "How wide is a representative main stroke relative to a typical letter in the same specimen?",
        (
            "Hairline or extra light",
            "Light text weight",
            "Ordinary reading weight",
            "Clearly bold",
            "Extra heavy headline or black",
        ),
    ),
    (
        "pressure",
        "How much does the pen width change within and across the principal strokes?",
        (
            "Near-constant pen",
            "Slight modulation",
            "Moderate, clearly visible changes",
            "Very distinct thin and thick strokes",
            "Extreme thick / thin calligraphic or hairline contrast",
        ),
    ),
    (
        "caps",
        "Inspect the ends of ordinary strokes. How round are these ends? Ignore loops inherent to the alphabet.",
        (
            "Consistently squared-off or sharp",
            "Mainly cut with a little softness",
            "A mixture",
            "Repeated visibly curved ends",
            "Nearly every stroke has a semicircular end",
        ),
    ),
    (
        "serifs",
        "How consistently are flares, triangular stops or serifs added at the ends of strokes?",
        (
            "None",
            "Rare slight flares",
            "Clearly visible on some strokes",
            "Prominent on many strokes",
            "Distinctly ornamental, exaggerated serifs",
        ),
    ),
    (
        "gesture",
        "How much do you see the personal movement of a writing hand in the strokes? Curved letters alone are not handwriting.",
        (
            "Mechanical geometric type",
            "Typeset with subtle hand influence",
            "An informal hand-made design",
            "Strong pen or brush gestures",
            "Raw spontaneous handwritten marks",
        ),
    ),
    (
        "structure",
        "How much playful distortion or deliberate exaggeration is built into the lettering, ignoring rotation of the image?",
        (
            "Restrained conventional type",
            "Slight stylization",
            "Noticeably individual shapes",
            "Strong graphic distortion",
            "Extreme decorative display lettering",
        ),
    ),
    (
        "texture",
        "Rate physical interruptions or irregular ink deposits in the strokes themselves. Ignore scan artifacts.",
        (
            "Entirely solid and clean",
            "Slightly textured",
            "Noticeable broken or frayed marks",
            "Strongly worn, distressed or brushy",
            "Very fragmented ink",
        ),
    ),
)


MATCH_CONTEXT = (
    "The first image is lettering from a comic. The second is the type used to set the localized comic. "
    "They have been shown at a similar print scale. Ignore differences in script, words, orientation, spacing, "
    "punctuation, pixel softness, background and alignment. Judge the marks as a reader would at normal size."
)

MATCH_INSTRUCTION = (
    "Does replacing the first lettering by the second preserve the typographic voice? Compare the usual weight "
    "relative to letters, whether pressure is even or changes, the cuts or rounding at stroke ends and "
    "whether the gesture feels typeset, casually handwritten, brush-drawn or decorative. "
    "Prefer a convincing visual substitute even across writing systems. "
    "Being generically readable or sharing one trait is not a match."
)

MATCH_LEVELS = (
    "Obviously from a different family of drawing styles.",
    "Some analogy but a major trait such as weight, pressure or handwriting is wrong.",
    "A plausible fallback that would still look noticeably different.",
    "Very similar visual effect; only minor differences in weight, rhythm or finish.",
    "Exceptionally convincing in the translated speech balloon across nearly all traits.",
)

ATTRIBUTE_QUESTIONS = tuple(Question(*item) for item in ATTRIBUTES)
DETAIL_QUESTIONS = tuple(Question(*item) for item in DETAIL_RUBRIC)
PROFILE_VERSION = cache_key(ATTRIBUTES, ATTRIBUTE_CONTEXT, DETAIL_RUBRIC, DETAIL_CONTEXT)

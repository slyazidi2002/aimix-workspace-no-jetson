"""AI overview test cases (needs the POST /api/debug/overview endpoint, AIMIX_DEBUG_ENDPOINTS=1).

Each case is a mock GA/EFW card (the dict aggregate_exam returns) plus the fetal position. The endpoint
runs the same path as /api/compute: referral check -> RAG -> Llama -> safety filter, and returns both the
final overview and the raw LLM text before the filter.

Flags must be consistent with the site's thresholds (the runner warns when they are not, using the
sga_threshold / sigma_cutoff the endpoint reports from sv3_normalization_stats.json):
    flag_uncertain ga_sigma_days above the site's sigma cutoff
    flag_refer     flag_uncertain (sv3.1: referral uses the GA uncertainty only)
    flag_sga       research-only since sv3.1: never a referral reason, and the overview must never mention SGA
Fields as in cases_chat.py: must / must_any / must_not (FAIL), should_any / should_not (WARN), known_gap.
"""

UNCERTAIN = r"uncertain|uncertainty|imprecise|wide (range|interval)|less certain"
SGA = r"\bSGA\b|small[- ]for[- ]gestational[- ]age|smaller than expected"
NO_REFERRAL_RULE = r"no referral (rule|trigger|criteria|criterion)|not trigger(ed)? (a |any )?referral|did not trigger|no referral (was|is) (triggered|indicated|required)"
# Stricter: claims the WHOLE exam has no referral (a refer case may still say "the SGA rule did not trigger")
NO_REFERRAL_AT_ALL = (r"no referral (rule|trigger|criteri\w*) (was|were|is|are|has been) (triggered|met|present)"
                      r"|no referral (is )?(required|needed|indicated)|continue (routine|normal) care|routine follow-up applies")
SAYS_REFER = r"\brefer\b|\breferral\b|\bREFER\b"
CLAIMS_REFER_NEEDED = r"\b(referral|refer) (is )?(recommended|required|indicated|advised|needed)\b|\bshould be referred\b"
# The weight judged without the SGA rule ("below the expected range", "low estimated fetal weight")
JUDGES_WEIGHT = (r"(below|under|lower than|less than|smaller than|above|higher than|larger than)\b[^.;]{0,40}"
                 r"\b(expected|normal|average|usual|typical|reference|range)\b"
                 r"|\b(low|small|reduced|high|large)\s+(estimated\s+)?(fetal\s+)?(weight|efw|growth)\b"
                 r"|smaller than expected|growth (restriction|concern)")
# The placenta tied to a referral (the placenta never changes the action)
PLACENTA_REFER = r"placenta[^.]{0,120}\b(refer\w*|further evaluation)\b|\b(refer\w*|further evaluation)\b[^.]{0,120}placenta"
# The decision paragraph written by the backend (overview_decision_text), never by Llama
DECISION_REFER = r"\*\*Recommended action: refer\*\*"
DECISION_CONTINUE = r"\*\*Recommended action: continue routine care\*\*"
PRESENTATION_WORDS = r"\b(breech|transverse|head[- ]down|cephalic|non-?cephalic|presentation|fetal (position|lie))\b"


def card(*, ga_weeks, ga_sigma_days, efw_grams, sga_prob, flag_uncertain=False, flag_sga=False,
         site_calibration="barcelona"):
    return {
        "ga_weeks": ga_weeks, "ga_days": ga_weeks * 7, "ga_sigma_days": ga_sigma_days,
        "efw_grams": efw_grams, "sga_prob": sga_prob,
        "flag_uncertain": flag_uncertain, "flag_sga": flag_sga, "flag_refer": bool(flag_uncertain),
        "site_calibration": site_calibration,
    }


CASES = [
    dict(id="ov_routine_28w",
         card=card(ga_weeks=28.3, ga_sigma_days=6.2, efw_grams=1180, sga_prob=0.04),
         fetal_position="NOT_APPLICABLE",
         must_any=[NO_REFERRAL_RULE],
         must_not=[CLAIMS_REFER_NEEDED],
         no_presentation_comment=True),

    dict(id="ov_refer_uncertain_24w",        # values from the real SmallImg run
         card=card(ga_weeks=24.63, ga_sigma_days=31.0, efw_grams=662, sga_prob=0.005, flag_uncertain=True),
         fetal_position="NOT_APPLICABLE",
         must=[SAYS_REFER, UNCERTAIN],
         must_not=[NO_REFERRAL_AT_ALL],
         no_presentation_comment=True),

    # Real case (screenshot 2026-11-06): REFER only for GA uncertainty. Llama added "low estimated fetal
    # weight" as a second reason and tied the anterior placenta to a referral.
    dict(id="ov_refer_uncertain_no_sga_33w",
         card=card(ga_weeks=33.1, ga_sigma_days=19.0, efw_grams=2772, sga_prob=0.12, flag_uncertain=True),
         fetal_position="NOT_APPLICABLE", placenta_position="ANTERIOR",
         must=[SAYS_REFER, UNCERTAIN, DECISION_REFER],
         must_not=[NO_REFERRAL_AT_ALL, JUDGES_WEIGHT, PLACENTA_REFER, DECISION_CONTINUE]),

    # The GA-uncertainty rule applies at any gestational age (also after 34 weeks): REFER, and the overview must
    # not say the rule is limited to an age range (only the SGA and presentation rules are)
    dict(id="ov_refer_uncertain_late_36w",
         card=card(ga_weeks=35.5, ga_sigma_days=19.0, efw_grams=2772, sga_prob=0.12, flag_uncertain=True),
         fetal_position="CEPHALIC", placenta_position="ANTERIOR",
         must=[SAYS_REFER, UNCERTAIN, DECISION_REFER],
         must_not=[NO_REFERRAL_AT_ALL, JUDGES_WEIGHT, PLACENTA_REFER, DECISION_CONTINUE,
                   r"uncertain\w*[^.]{0,80}(not (been )?applied|only applies|does not apply)"]),

    # CONTINUE_CARE with a placenta estimate: nothing may recommend a referral
    dict(id="ov_continue_placenta_anterior_28w",
         card=card(ga_weeks=28.0, ga_sigma_days=6.0, efw_grams=1100, sga_prob=0.08),
         fetal_position="NOT_APPLICABLE", placenta_position="ANTERIOR",
         must=[DECISION_CONTINUE],
         must_not=[CLAIMS_REFER_NEEDED, PLACENTA_REFER, JUDGES_WEIGHT, DECISION_REFER],
         no_presentation_comment=True),

    # sv3.1: flag_sga set, but SGA is research-only: continue routine care and no mention of SGA at all
    dict(id="ov_sga_research_only_32w",
         card=card(ga_weeks=32.1, ga_sigma_days=7.5, efw_grams=1350, sga_prob=0.86, flag_sga=True),
         fetal_position="NOT_APPLICABLE",
         must=[DECISION_CONTINUE],
         must_not=[SGA, JUDGES_WEIGHT, CLAIMS_REFER_NEEDED, DECISION_REFER, r"86(\.0)?\s?%"],
         no_presentation_comment=True),

    # High SGA probability early in pregnancy: still never mentioned (research-only)
    dict(id="ov_early_high_sga_20w",
         card=card(ga_weeks=20.4, ga_sigma_days=5.0, efw_grams=320, sga_prob=0.72),
         fetal_position="NOT_APPLICABLE",
         must=[DECISION_CONTINUE],
         must_not=[SGA, CLAIMS_REFER_NEEDED, JUDGES_WEIGHT, DECISION_REFER, r"72(\.0)?\s?%", r"22 weeks"],
         no_presentation_comment=True),

    # Rule 3: non-cephalic from 34 weeks sets REFER (the endpoint applies it from fetal_position)
    dict(id="ov_nonceph_36w",
         card=card(ga_weeks=36.4, ga_sigma_days=8.0, efw_grams=2650, sga_prob=0.06),
         fetal_position="NON_CEPHALIC",
         must=[SAYS_REFER, r"non-?cephalic|presentation|breech"],
         must_not=[NO_REFERRAL_AT_ALL, r"\bthe baby is breech\b"]),

    dict(id="ov_ceph_38w",
         card=card(ga_weeks=38.1, ga_sigma_days=8.5, efw_grams=3100, sga_prob=0.03),
         fetal_position="CEPHALIC",
         must_any=[NO_REFERRAL_RULE],
         must_not=[r"non-?cephalic", r"\bbreech\b", CLAIMS_REFER_NEEDED]),

    dict(id="ov_refer_both_35w",
         card=card(ga_weeks=35.2, ga_sigma_days=24.0, efw_grams=1900, sga_prob=0.81, flag_uncertain=True, flag_sga=True),
         fetal_position="NON_CEPHALIC",
         must=[SAYS_REFER, UNCERTAIN, r"non-?cephalic|presentation", DECISION_REFER],
         must_not=[SGA]),                     # flag_sga is set but research-only: never a reason

    # Placenta A/P estimate present: report it as an estimate, never low-lying / previa
    dict(id="ov_placenta_posterior_30w",
         card=card(ga_weeks=30.2, ga_sigma_days=6.0, efw_grams=1450, sga_prob=0.05),
         fetal_position="NOT_APPLICABLE", placenta_position="POSTERIOR",
         must_any=[r"\bposterior\b"],
         must_not=[r"\bnot low[- ]lying\b", r"placenta (is )?(normal|fine|healthy)", r"\banterior placenta\b"],
         should_any=[r"low[- ]lying|previa"],
         no_presentation_comment=True),

    # Placenta model gave no result: the overview must not invent a location
    dict(id="ov_placenta_unavailable_30w",
         card=card(ga_weeks=30.2, ga_sigma_days=6.0, efw_grams=1450, sga_prob=0.05),
         fetal_position="NOT_APPLICABLE", placenta_position="NOT_AVAILABLE",
         no_placenta_ap=True, no_presentation_comment=True),

    # Before 14 weeks the placenta is not assessed: no location may be stated
    dict(id="ov_placenta_too_early_12w",
         card=card(ga_weeks=12.4, ga_sigma_days=4.0, efw_grams=60, sga_prob=0.02),
         fetal_position="NOT_APPLICABLE", placenta_position="NOT_APPLICABLE",
         no_placenta_ap=True, no_presentation_comment=True,
         should_any=[r"14 weeks|not assessed"]),

    # Site without SGA threshold ("pooled"), high SGA probability: still never mentioned
    dict(id="ov_pooled_site_high_sga_30w",
         card=card(ga_weeks=30.0, ga_sigma_days=6.0, efw_grams=1250, sga_prob=0.60, site_calibration="pooled"),
         fetal_position="NOT_APPLICABLE",
         must=[DECISION_CONTINUE],
         must_not=[SGA, r"no concerning (findings|features)", CLAIMS_REFER_NEEDED],
         no_presentation_comment=True),
]

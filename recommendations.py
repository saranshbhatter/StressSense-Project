
def generate_seven_day_plan(
    stress_level,
    sleep_hours,
    screen_time_hours,
    exercise_sessions_per_week,
    responsibility_load,
    social_support,
    anxiety_rating
):
    """
    Generate a general wellbeing plan based on the user's
    predicted stress level and reported lifestyle factors.

    This is a non-clinical wellbeing support feature.
    """

    stress_level = str(stress_level).strip().title()

    if stress_level not in {"Low", "Moderate", "High"}:
        raise ValueError(
            "stress_level must be Low, Moderate, or High."
        )

    recommendations = []

    # Tailor the overall plan to the predicted class.
    if stress_level == "High":
        focus = "Prioritize recovery, manageable tasks, and support."
        daily_actions = [
            "Choose one manageable priority and divide it into small steps.",
            "Take two short breaks away from work or study.",
            "Try five minutes of gentle breathing or quiet relaxation.",
            "Reach out to someone you trust if you feel overwhelmed.",
            "Review your commitments and postpone non-urgent tasks where possible.",
            "Make time for a relaxing activity that you enjoy.",
            "Reflect on which activities helped you feel more supported."
        ]
    elif stress_level == "Moderate":
        focus = "Build balance and prevent stress from accumulating."
        daily_actions = [
            "Write down your three main priorities for the day.",
            "Take a short movement break during study or work.",
            "Try five minutes of slow breathing or mindfulness.",
            "Plan a short conversation with a friend or trusted person.",
            "Break a demanding task into smaller, achievable steps.",
            "Make time for an enjoyable activity away from screens.",
            "Review your week and choose one helpful habit to continue."
        ]
    else:
        focus = "Maintain healthy routines and protect your wellbeing."
        daily_actions = [
            "Set a realistic plan for your main daily priorities.",
            "Take regular short breaks during work or study.",
            "Make time for a hobby or an activity you enjoy.",
            "Connect with a friend, family member, or trusted person.",
            "Include some gentle physical movement if appropriate for you.",
            "Create a relaxing wind-down routine before bed.",
            "Reflect on which habits help you maintain your balance."
        ]

    # Add tailored suggestions based on self-reported factors.
    personalized_tips = []

    if sleep_hours < 7:
        personalized_tips.append(
            "Sleep: consider a consistent bedtime and enough time "
            "for rest; individual sleep needs vary."
        )

    if screen_time_hours > 7:
        personalized_tips.append(
            "Screen time: try one short screen-free break and "
            "reduce non-essential screen use if practical."
        )

    if exercise_sessions_per_week < 3:
        personalized_tips.append(
            "Movement: consider gentle walking, stretching, or "
            "another activity you enjoy, at a comfortable pace."
        )

    if responsibility_load >= 4:
        personalized_tips.append(
            "Workload: prioritize essential tasks, break them into "
            "smaller steps, and ask for help when appropriate."
        )

    if social_support <= 2:
        personalized_tips.append(
            "Support: consider contacting a trusted person or "
            "identifying a supportive community or campus/work resource."
        )

    if anxiety_rating >= 8:
        personalized_tips.append(
            "You reported high anxiety. Consider talking to a qualified "
            "mental health professional if this persists or affects daily life."
        )

    # Build the seven-day plan.
    plan = []

    for day_number, action in enumerate(daily_actions, start=1):
        plan.append({
            "day": day_number,
            "focus": action
        })

    return {
        "stress_level": stress_level,
        "overall_focus": focus,
        "personalized_tips": personalized_tips,
        "seven_day_plan": plan,
        "disclaimer": (
            "These are general wellbeing suggestions, not a diagnosis "
            "or a substitute for professional care."
        )
    }


# Test the function when this file is run directly.
if __name__ == "__main__":
    example = generate_seven_day_plan(
        stress_level="Moderate",
        sleep_hours=6,
        screen_time_hours=8,
        exercise_sessions_per_week=2,
        responsibility_load=4,
        social_support=2,
        anxiety_rating=6
    )

    print("StressSense: Personalized Seven-Day Plan")
    print("=" * 50)
    print("Predicted stress level:", example["stress_level"])
    print("Overall focus:", example["overall_focus"])

    print("\nPersonalized tips:")
    for tip in example["personalized_tips"]:
        print("-", tip)

    print("\nSeven-day plan:")
    for item in example["seven_day_plan"]:
        print(f"Day {item['day']}: {item['focus']}")

    print("\nNote:", example["disclaimer"])

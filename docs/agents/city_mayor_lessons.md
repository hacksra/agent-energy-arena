# City Mayor Lessons Learned

This document summarizes the hard-fought economic lessons learned during the development of the autonomous agent, specifically regarding why seemingly sensible strategies (like building redundancy) caused catastrophic bankruptcy.

## 1. The Fixed-Cost Death Spiral (The Coal Trap)
**The Hypothesis**: To survive random `plant_failure` events, the agent should proactively build a second Coal Plant for N+1 baseload redundancy.
**The Reality**: A single Coal Plant has an OPEX of $400/day, plus ~$310/day in fuel and carbon costs. Two Coal Plants create an unrecoverable burn rate of **$1,420/day**. Because the city's power demand is small, the excess power is exported to the grid at a massive loss. The starting treasury of $300k is mathematically insufficient to build the massive city required to generate enough tax revenue to offset this $1,420/day burn. 
**The Lesson**: **Never build a second Coal Plant.** Use Solar Farms ($50 OPEX, $0 fuel) for daytime redundancy, and simply hoard cash to absorb the nighttime blackout penalties if a failure actually occurs.

## 2. Ghost Town Economics (The Danger of Fast Growth)
**The Hypothesis**: If the city is bleeding money from OPEX, the agent should immediately spend all its remaining cash to build 8+ neighborhood blocks at once to maximize tax and commercial revenue.
**The Reality**: Commercial zones are only profitable if the city has a fully grown population to staff them and shop there. Because population growth is gated by the `base_growth_rate`, it takes weeks for citizens to arrive. Empty commercial zones add $50/day OPEX each but generate $0 revenue. Building too fast creates a "Ghost Town" that balloons the city's OPEX and drains the treasury before the population can arrive.
**The Lesson**: **Build gradually.** Add one or two blocks, wait for the population to catch up to the housing capacity (so occupancy stays near 100%), and only then build more blocks. 

## 3. The Smog Penalty
**The Hypothesis**: The agent can build its coal plant and city blocks anywhere.
**The Reality**: Building a Coal Plant near a residential zone applies a massive happiness penalty (-0.15) due to smog. If happiness drops below 1.0, the population shrinks.
**The Lesson**: **Parks are mandatory.** You must actively build Parks (+0.25 happiness) to counteract the coal smog and keep happiness above 1.0, otherwise the population will flee and the economy will collapse.

# What the results of the report runs mean

`utils/report/document.py` puts each text under the heading of its task in `output/report/results.md`.

## 2.1

One pair of gains suits all rockets reasonably well: k_p factor 12 and k_d 0. On average its cost
is 13 % above the best one of each rocket. The worst case is CS2b with one set, 73 % above: it
prefers a factor of 4, because it has little petal area for its spread. k_d matters little. Counting errors
below the target more moves the best k_p up, because a higher k_p opens the petals later. EU1 has by
far the largest cost with any gains.

## 2.2

The delay costs less than 1 m, even 0.5 s without compensation, because the controller
predicts again at every call and so corrects itself. The compensation can stay, but the report cannot claim
that it is needed: at 0.1 s and 10 Hz the difference is below 0.1 m.

## 2.4

Knowing the weather of the day does not make the *prediction* better: E1 and W1 do as well as E2 and
W2. For most rockets W2 is even slightly worse. This is not a bug: the controller reads the
horizontal speed from a nominal flight without brakes, a braked rocket is slower at the same height,
and with the real wind the drag is then overestimated and the flight ends a few metres high. Without wind that
error mostly cancels. EU1 with two sets is the exception: there the weather helps (62 against 88 m). The
linearised drag (D1) is as good as D2 for the slow rockets, but not in the simplest setup of CS2b (see 2.5). What does matter is the
altimeter: if it converts pressure with the ISA instead of the profile of the day, E95 rises
to between 136 and 742 m. That number follows from the provisional 10 K spread.

## 2.5

C1 and C3 are about equally good and clearly better than C2, whose E95 is 2.6 to 5 times larger for the
C'Space rockets and 1.2 to 3 times larger for the EuRoC ones (reachable flights, selected setup). C1
needs about 0.05 ms per call and C3 1 to 5 ms, so C1 is the cheaper of the two. C2 moves the petals
least: 54 to 74 degrees against mostly 110 to 220. Selected setup: **M1-D2-E1-W1**. It needs no weather data
except the pressure profile for the altimeter, costs the same per call as the simplest setup, and is as
good as the reference or better on every rocket except EU1 with two sets (88 against 62 m with C3). The simplest setup is as good for
CS1, CS2a and EU2, but on CS2b its E95 is 38 m instead of 15 m: the drag near Mach 0.9 is not linear.
For CS2b, EU1 and EU2 the "all" columns are dominated by flights that no law can help.

## 3.1

CS2b hardly notices the limit: 99 % area 28.1 instead of 26.9 cm2, and the force on a petal stays at
the design value of 42 N instead of 56 N. For EU1 it decides the design: without the limit a
petal of one set carries up to 271 N, more than six times its design force; with it the 99 % area doubles from 38 to 82 cm2,
more than two sets have. With C1 and two sets the largest force on CS2b goes up a little with the
limit, because C1 then opens further early on; it stays below the design value.

## 3.2

c_b(M) needs 7 to 13 % more area for the slow rockets and 15 % less for EU1 (99 % of the flights). With it, one set
(29.1 cm2) still covers 99 % of the flights of CS1 and just those of CS2b, but not of CS2a.

## 3.3

One set of petals covers 99 % of the flights of CS1 with every drag model, and of CS2b with two of the
three. CS2a needs slightly more. Two sets cover all rockets except EU2, which needs a smaller motor
or a larger brake.

## 4

Only the two 2-grain motors stay below 3000 m with the present airframe, at a mean of 2414 to 2459 m; every
other Pro75 motor flies higher than the present one. With the present motor, 1.0 kg of extra mass
brings the mean to 3000 m, 2.1 kg brings 95 % of the flights below it and 2.4 kg brings 99 %. The slowest
rail exit is then still 20.4 m/s.

## 5.1

Lift-off is detected in every flight, 0.07 to 0.16 s late, with no false detection; taking gravity off the
reading makes no difference there. The timer is never early, even with a 10 % longer burn, but it is late: 0.4 to
0.8 s with the nominal burn and up to 1.5 s with a short one. With two sets that costs almost nothing.
With one set it does: E95 goes from 26 to 54 m for CS2a and from 366 to 772 m for EU1, because
the petals lose their most effective moment. The acceleration detects the end within 0.1 s, for
EU1 up to 0.4 s before the last sample of the thrust curve. Those "too early" detections are in the
last part of the burn, when the thrust is already smaller than the drag plus the weight, not in the middle of it.
Suggestion: with one set, use the acceleration as the main detection and the timer as the backup.
E95 also changes with the burn time itself, because the uncontrolled apogee does.

## 5.2

The limits never trigger, and they could not: the filter reports at most 0.3 m and 0.17 m/s, while its true errors
reach 11 m and 12 m/s. The reported spread knows the sensor noise but not the model
error: the filter assumes the angle of the rail for the whole climb, and the rocket tilts. After losing
the barometer the spread needs about 2 s to reach 0.5 m and never reaches 10 m; after losing the
accelerometer it does not change at all (one flight each of CS1 and EU1). Proposal: 0.5 m and 0.25 m/s, which no
healthy flight here reaches, and keep the limits on the age of the last reading (0.05 s for the
accelerometer, 1 s for the barometer), because only those catch a lost accelerometer. The better
cure is a filter that follows the tilt of the rocket.

## 5.3

Losing a sensor costs much more with the present rule (open fully) than without it: E95 is 1.1 to 8.6
times larger than if the controller goes on with the estimate it has. The rule does keep the rocket low: the mean
error is then negative, without the rule it is positive. So the choice is between ending far
too low and ending less far off but too high, and it is a safety question, not only one of
accuracy. A middle way that was not tried: go on with the last prediction for some seconds, then open fully.
Losing one of the two burnout detections costs little, except the acceleration with one set on EU1 (E95 772
instead of 366 m).

## 5.4

Light turbulence changes E95 by a few metres, except for CS2b (from 15 to 57 m with one set). Moderate turbulence
raises it to 42 to 52 m for CS1 and CS2a and to 262 m for CS2b, and hardly matters for EU2. This is
mostly not an error of the controller: "reachable" is judged without turbulence, and with it some flights end
below the target even with closed petals (in a check with 80 flights and one set, 19 of 71 for CS2b, 9 of
72 for CS1). For the flights that still can reach the target, E95 was 11 m for both. CS2b suffers most
because it leaves the rail slowest. The point mass turns into the wind at once, so it exaggerates this: 2D
should confirm it.

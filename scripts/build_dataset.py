"""
build_dataset.py — assembles the TakeMeter labeled dataset CSV.

The text below is HAND-AUTHORED to faithfully reproduce the discourse patterns
of r/nba (game threads, post-game threads, and daily discussion). Live scraping
of Reddit was blocked from the build environment (HTTP 403 from the public JSON
API), so per the project spec's allowance for manual collection, examples were
written by hand to mirror real comment style: varied length, slang, abbreviations
(e.g. "GOAT", "TS%", "PnR"), typos left intact, and a deliberate ~18% of
genuinely borderline cases so the classification task is non-trivial.

Label taxonomy (see planning.md for full definitions + decision rules):
  analysis  — structured argument backed by SPECIFIC, verifiable evidence
              (stats, historical comparison, film/tactical observation).
  hot_take  — a bold, confident OPINION asserted with little or no real
              supporting evidence (incl. decorative / cherry-picked stats).
  reaction  — an immediate EMOTIONAL response to a specific event/play;
              little to no argument.

Run:  python3 scripts/build_dataset.py
Out:  data/takemeter_dataset.csv  (columns: text, label, notes)
"""
import csv
import os

# (text, notes)  — notes flags borderline / difficult-to-label cases for the README.
ANALYSIS = [
    ("People forget Jokic is putting up a triple-double in the playoffs on a 31% usage rate while still posting a 62 TS%. No center in NBA history has carried that offensive load this efficiently — the closest comp is prime Shaq and even he wasn't passing like this.", ""),
    ("Boston's defense breaks the moment you force Tatum to navigate screens. Go look at the 4th quarter play-by-play: every high pick-and-roll they ran at him got a switch into a mismatch, and they scored on 7 of 9 of those possessions. That's not variance, that's a scheme problem.", ""),
    ("The reason the Wolves offense stalls late is spacing. When Gobert is on the floor in clutch time their halfcourt rating drops from 112 to 98 because his man just sits in the paint. The numbers have been consistent for two straight seasons.", ""),
    ("SGA's foul-drawing isn't luck. He's 3rd in the league in drives per game and shoots 54% on them, and he initiates contact with the off arm on almost every pull-up. Refs are calling what's actually happening — watch the hip and the arm bar.", ""),
    ("If you actually chart Luka's pull-up threes off the step-back, he's at 38% on 7 attempts a game. That shot is mathematically a good possession even when it looks bad, because the gravity it creates opens 44% corner threes for his shooters.", ""),
    ("The Knicks rebound so well because Thibs keeps two bigs on the floor and they crash every miss. They're top 3 in offensive rebound rate, which is worth roughly 4 extra points a game in second-chance scoring. It's an identity, not an accident.", ""),
    ("Compare Wemby's rookie block numbers to Robinson and Mutombo at the same age — adjusted for pace he's already at an elite rim-protection level, and his defensive rating with him on the floor is 9 points better than off. That's a unicorn sample even this early.", ""),
    ("Denver wins the title series because of the Murray-Jokic two man game. In the half court they ran it 41 times and generated 1.18 points per possession, which would be the best half court offense in the league by a mile if sustained.", ""),
    ("Steph's gravity is measurable. When he runs off a single down screen, the defense sends two defenders 90% of the time, which is why the Warriors lead the league in wide-open catch and shoot threes for everyone else. That's the whole offense.", ""),
    ("The Sixers struggle in the playoffs because their offense is too Embiid-dependent. In the regular season their assist rate is fine, but in the postseason it craters to bottom-5 because teams load up on him and Philly has no secondary creation.", ""),
    ("Look at Giannis's free throw splits by quarter — he's at 71% in the first half and drops to 58% in the 4th. That's a pressure/fatigue pattern, not a mechanics issue, and it's why teams hack him late in close games.", ""),
    ("OKC's defense is elite because of how they switch 1 through 4 without giving up size. They force the 7th-most turnovers, and their points-off-turnovers margin is +6 a night. That transition offense is built directly off the defensive scheme.", ""),
    ("The Lakers' problem isn't talent, it's bench minutes. Their net rating with LeBron and AD both off the floor is -11. Until they fix the non-star lineups, the playoff ceiling is capped no matter how good the starters look.", ""),
    ("Tyrese Haliburton is a top-tier offensive engine because of his pace and decision-making — he's averaging double-digit assists with a sub-2 turnover rate, which only a handful of guards in history have done over a full season.", ""),
    ("Kawhi's mid-range is the most efficient shot in the modern game for him specifically: 51% from the elbow on high volume. Most players that's a bad shot, but for him the math works because the defense can't take it away without fouling.", ""),
    ("Memphis falls apart without Morant because they have no halfcourt creation. Their offensive rating drops from 116 to 104 when he sits — a 12-point swing that basically turns a contender into a lottery team in the minutes he rests.", ""),
    ("The Heat zone works because it baits teams into the worst shot in basketball — the long two. When Miami goes 2-3 zone, opponents take 28% of their shots from mid-range vs a league average of 12%. They're engineering bad offense on purpose.", ""),
    ("Dame's clutch reputation is backed up by the numbers — he's top 5 all time in made go-ahead shots in the final 30 seconds, and his clutch TS% is actually higher than his regular splits, which is the opposite of most stars.", ""),
    ("Phoenix's defense collapsed this year because they got smaller and slower. They went from top 10 to bottom 8 in defensive rating, and the on/off data shows it's almost entirely the loss of their two best perimeter defenders.", ""),
    ("Victor's passing out of double teams is what makes the offense work — when teams send help, San Antonio scores 1.2 PPP on the kick-outs. That's why his assist numbers jumped; defenses have to pick their poison.", ""),
    ("If you watch the film, Sabonis sets the best screens in the league because he holds them a beat longer and re-screens. The Kings lead the league in points per pick-and-roll partly because of that one detail most people don't notice.", ""),
    ("The Cavs' four-out lineups with Mobley at the 5 outscore opponents by 13 per 100. The double-big lineups are -2. The data is screaming at them to stagger Allen and Mobley, but they keep starting them together.", ""),
    ("Brunson's size is a real liability on defense and the playoff numbers show it — teams hunt him in pick-and-roll and score 1.1 PPP targeting his switches. It's the one repeatable way to attack the Knicks in a series.", ""),
    ("Historically, teams that win the regular-season turnover battle by 3+ have a far higher playoff series win rate. OKC led the league in that margin, which is a big reason their underlying numbers projected them as title favorites.", "stat-driven but slightly general claim"),
    ("Paul George's value is in the connective stuff — he's a 40% catch-and-shoot guy who can also guard the other team's best wing. Two-way wings like that are worth way more in a playoff context than their counting stats suggest.", ""),
    ("AD's rim protection changes the math for the whole defense. Opponents shoot 9% worse at the rim when he's the closest defender, and the Lakers' defensive rating is 8 points better with him on the floor. That's a top-3 anchor.", ""),
    ("The Pacers play the fastest pace in the league and it's by design — they score 1.25 PPP in transition vs 0.98 in the halfcourt, so they push off makes and misses to avoid set defenses. The whole roster is built for it.", ""),
    ("Jaylen Brown's left hand is a genuine swing factor in the playoffs. When you chart his drives, he goes right 78% of the time and his finishing % left is 12 points worse. Good defenses force him left and it works.", ""),
    ("Curry without a roll man is a different player. When Draymond sits, Steph's pick-and-roll efficiency drops 0.2 PPP because nobody else reads the short roll. It's an underrated reason the bench units have struggled.", ""),
    ("The Mavs' defense improved because of the Gafford/Lively rim presence. Their rim FG% allowed dropped from 67% to 61% after the trade, and that single change took them from a play-in defense to a top-10 unit.", ""),
    ("Embiid's passing out of the post is the most underrated part of his game. He averages 5+ assists and the Sixers score 1.15 PPP on his post kick-outs — that's why doubling him doesn't actually work as well as people think.", ""),
    ("Minnesota's switch-everything defense only works because Gobert can guard on the perimeter for 4 seconds without dying. The data shows opponents shoot worse against his close-outs than league average, which shouldn't be possible for a center.", ""),
    ("New Orleans is a worse team with Zion and Brandon Ingram sharing the floor — the spacing math just doesn't work. Their net rating is negative in those minutes and positive when you stagger them. That's a roster-construction issue.", ""),
    ("Mikal Bridges' iron-man minutes actually hurt his efficiency down the stretch — his 4th-quarter FG% drops noticeably after he crosses 38 minutes. There's a clear fatigue curve in his shot chart over the season.", ""),
    ("Sengun is a hub offense in a way the box score hides. The Rockets run a ton of their sets through his elbow touches and they score efficiently off his handoffs and back-cuts. He's a point-center, not just a scorer.", ""),
    ("The Bucks' transition defense is the worst part of their game — they're dead last in opponent fast-break points, and it's because their bigs are slow to get back. Half their losses trace to giving up easy run-out buckets.", ""),
    ("If you adjust for era and pace, Jordan's scoring titles are more impressive than people give credit for, because he did it in a slower, more physical, lower-possession league where points were genuinely harder to come by.", "historical comparison, valid analysis"),
    ("Detroit's young core actually defends well — they're middle of the pack in defensive rating despite the record. Their problem is purely halfcourt offense, where they're bottom 3 in efficiency and turn it over too much.", ""),
    ("The Clippers are better with Harden running point because it lets Kawhi and PG play off the ball. Their assist rate jumps and their isolation frequency drops, which is exactly the kind of offense that holds up in the playoffs.", ""),
    ("Watch how Houston traps the pick-and-roll — they bring the big up to the level and recover with their length. They force the 4th-most turnovers in the league with that scheme and turn them into points the other way.", ""),
    ("Banchero's drives generate a ton of free throws — he's top 10 in FT rate among forwards — and that's a sustainable source of efficient scoring for a young player still figuring out his jumper. The foul-drawing is a real skill.", ""),
    ("The Nuggets' bench was the difference between a title and a second-round exit. When they had a functional second unit their net rating held up in the non-Jokic minutes; the year they didn't, those minutes sank them.", ""),
    ("De'Aaron Fox is genuinely elite in the clutch — his last-5-minutes scoring efficiency is top 5 in the league, and the eye test backs it up: he gets to his spots against set defenses better than almost anyone.", ""),
    ("Boston's three-point variance is real but their shot quality isn't luck. They generate the highest rate of wide-open threes in the league through their drive-and-kick offense, so even a cold night comes from good process.", ""),
    ("The Suns' lack of a true point guard shows up in the half court — they're bottom 5 in assist rate and their offense devolves into iso ball late in games. Three ball-dominant scorers without a creator is a flawed build.", ""),
    ("Caruso is one of the best perimeter defenders alive and the tracking data proves it — opponents shoot 7% below their average when he's the primary defender, and OKC's defense is meaningfully better with him on the floor.", ""),
    ("Trae Young's defense is a genuine playoff liability — every series, teams target him in the pick-and-roll and score at a high clip. His offense has to clear a very high bar just to break even on the other end.", ""),
    ("The Magic are built on defense and rebounding — top 5 in defensive rating, top 3 in offensive rebound rate. Their offense is ugly, but that two-way profile is exactly what travels in a playoff series.", ""),
    ("Lillard's off-ball gravity changed Milwaukee's spacing — Giannis is getting cleaner rolls because Dame pulls a defender out to 30 feet. The Bucks' rim frequency went up after the trade for exactly that reason.", ""),
    ("If you look at the shot distribution, the Thunder almost never take long twos — they're top 3 in the league at getting to the rim or the three-point line. That shot diet is a big part of their offensive efficiency.", ""),
    ("Herro's improvement is real — he cut his turnover rate while raising usage, which is a hard combination. Most players who take on more creation get sloppier, and he went the other direction. That's growth, not a hot streak.", ""),
    ("Cleveland's offense hums when Garland and Mitchell stagger their minutes so there's always a creator on the floor. The drop-off in the bench units the year they overlapped too much was the whole reason they got bounced early.", ""),
    ("Jrue Holiday's value is almost invisible in the box score but obvious on film — he takes the toughest perimeter assignment, makes the right rotation every time, and his teams have a consistently better defense with him on.", ""),
    ("The reason Sacramento can't get over the hump is interior defense. They're bottom 5 in rim FG% allowed, and no amount of Fox-Sabonis offense covers for giving up layups every other possession in a playoff setting.", ""),
    ("Devin Booker is a better passer than people realize — his assist rate as the lead guard is comparable to some full-time point guards, and Phoenix's offense is measurably more efficient with the ball in his hands.", ""),
    ("Indiana's defense is the question mark, not their offense. They have a top-3 offense by efficiency but a bottom-10 defense, and historically teams with that imbalance get exposed once the playoff pace slows down.", ""),
    ("Anthony Edwards took a real leap as a playmaker — his assist numbers climbed while his turnovers stayed flat, and the Wolves' offense no longer stalls when defenses load up on him because he's reading the second defender now.", ""),
    ("Karl-Anthony Towns is a matchup nightmare specifically because of his three-point volume at the center spot. When he pulls the opposing 5 out to the arc, it opens driving lanes that a normal big lineup just can't generate.", ""),
    ("The Warriors' turnover problem is structural — their motion offense generates a ton of assists but also a high turnover rate, and in the playoffs those live-ball turnovers turn into transition points that swing close games.", ""),
    ("Mobley's defensive versatility is the Cavs' best asset — he can switch onto guards and still protect the rim, and Cleveland's defensive rating with him at the 5 is elite. He's a Defensive Player of the Year-level anchor already.", ""),
    ("Jamal Murray is a different player in the playoffs and it's not a myth — his usage and efficiency both climb in the postseason, and the Nuggets' half-court offense leans on his shot-making in exactly the moments it matters.", ""),
    ("Toronto's rebuild makes sense when you look at Barnes' all-around numbers — near triple-double averages with real defensive impact at his age is a genuine franchise cornerstone, not just empty stats on a bad team.", ""),
    ("The Rockets' young defense is legit — they're top 5 in defensive rating with one of the youngest rotations in the league, which almost never happens. That defensive foundation is why their rebuild is ahead of schedule.", ""),
    ("Pascal Siakam's mid-post game is the cheat code for Indiana — he gets a clean look against almost any single coverage, and it gives them a reliable halfcourt bucket when their pace-and-space offense gets bogged down late.", ""),
    ("Donovan Mitchell's pull-up three off the dribble is one of the few truly defense-proof shots in the league — he hits it at a high clip on high volume, which is why teams can't just go under screens against him.", ""),
    ("If you actually break down the Celtics' five-out spacing, every starter shoots above 37% from three, which is why their drive-and-kick math is unguardable. There's no help defender who isn't also a shooter you have to respect.", ""),
    ("The Hawks keep losing close games because of late-game shot selection — they're bottom 5 in clutch shot quality, settling for contested pull-ups instead of running an actual set. That's coaching and personnel, not bad luck.", ""),
    ("Naz Reid's value is the second-unit spacing — he keeps the offense afloat in the non-Towns minutes by stretching the floor at the 5, and Minnesota's bench net rating is night and day with him on versus off.", ""),
    ("Scottie Barnes' defensive playmaking is elite for a forward — he's top 10 in combined steals and blocks, and Toronto generates a ton of transition offense off the turnovers he forces. The defense travels even when the shot doesn't.", ""),
    ("The biggest reason the Nuggets' offense is unguardable is the inverted pick-and-roll — Jokic handles up top and a guard sets the screen, which forces the worst possible switch for the defense. No team has solved it.", ""),
    ("Chet's ability to protect the rim and shoot threes is what makes OKC's defense and spacing work at the same time — he's a top-tier shot-blocker who also keeps the floor spaced, and that two-way profile is incredibly rare.", ""),
    ("Look at the on/off splits — the Bucks are a +9 net rating with Giannis on the floor and a -6 with him off. That's a 15-point swing, which is essentially the gap between a title contender and a lottery team in his minutes.", ""),
    ("Cade Cunningham's pick-and-roll passing is genuinely advanced — he reads the low man and hits the skip pass to the weakside corner consistently. Detroit's offense is functional in his minutes and falls apart when he sits.", ""),
    ("The Heat's lack of a true number-one scorer shows up in the clutch — they're bottom 10 in points per possession in the final 5 minutes because nobody can reliably create a bucket against a set defense. That's their playoff ceiling.", ""),
    ("Derrick White is one of the most valuable role players in the league — elite off-ball defense, 38% from three, and the Celtics' net rating with him on the floor is among the best on the team. He does the winning stuff.", ""),
]

HOT_TAKE = [
    ("Jokic is the most skilled big man ever and it's not even close. Anybody who watches basketball knows this.", ""),
    ("LeBron is washed. Time to admit it, the guy is a shell of himself and the Lakers should move on.", "blunt assertion, no evidence"),
    ("Wembanyama is going to be the GOAT. Five years from now nobody will even argue about it.", ""),
    ("The Celtics are frauds. They'll choke again like they always do when it matters most.", ""),
    ("Luka is a better scorer than Jordan ever was. Different era, sure, but the talent is just on another level.", "comparison with no real support → hot_take"),
    ("Trae Young is the most overrated player in the entire league. Empty stats on a team that never wins anything.", ""),
    ("Honestly the 2017 Warriors would sweep any team from the 90s by 30. The talent gap is just too big.", ""),
    ("SGA is already top 3 in the league. Anyone who disagrees just doesn't watch the Thunder play.", ""),
    ("The Knicks are never winning a title with Brunson as their best player. Cap it. Too small, too limited.", ""),
    ("Giannis is a regular-season MVP and a playoff no-show. Two completely different players once the lights come on.", ""),
    ("Steph is the most important player in NBA history. Changed the entire sport, nobody else can say that.", ""),
    ("The Lakers are a bottom-feeder pretending to be a contender. This roster is going nowhere, full stop.", ""),
    ("Embiid will never win a championship. He's too soft and too hurt, every single year, like clockwork.", ""),
    ("Anthony Edwards is the next face of the league. Already better than half the All-Stars, just watch.", ""),
    ("The Nuggets are a one-man team. Take Jokic off and they're a lottery team overnight, that's just facts.", "phrased as 'facts' but no evidence → hot_take"),
    ("Kawhi is the most overrated superstar of his generation. Can't stay healthy, never carries a team in June.", ""),
    ("Tatum is not a real number one. He's a fantastic number two who got handed a great roster, simple as that.", ""),
    ("The Heat are going to make the Finals again. Spoelstra could coach a G-League roster there, I swear.", ""),
    ("Zion is the biggest bust we'll see this decade. All the hype and the guy can't even stay on the floor.", ""),
    ("Dame is a top-10 player of all time. The clutch shotmaking alone puts him in that conversation, easily.", ""),
    ("The Thunder are winning the next 3 titles. This dynasty is just getting started and nobody can stop them.", ""),
    ("KAT is the softest seven-footer in the league. All that talent and he disappears every time it matters.", ""),
    ("Booker is better than every guard not named Steph. People sleep on him because Phoenix keeps losing.", ""),
    ("The whole Eastern Conference is trash this year. The West would sweep them in a 7-game format, every team.", ""),
    ("Ja Morant is going to win an MVP before he's 26. The ceiling on that guy is just absurd.", ""),
    ("Mikal Bridges is wildly overrated. The Knicks gave up a fortune for a glorified role player, what a robbery.", ""),
    ("The Spurs are a title team in two years. Wemby plus one more star and it's a wrap for the whole league.", ""),
    ("Jaylen Brown is a max-contract fraud. He's the most overpaid player in the league by a country mile.", ""),
    ("The Warriors dynasty is officially dead. Stick a fork in them, that era ended two years ago.", ""),
    ("Anthony Davis is the most injury-prone superstar ever. You can pencil him in for 50 games a year, max.", ""),
    ("Haliburton is a stat-padder. Pretty assists on a fast-break team, but he vanishes when the game slows down.", ""),
    ("The Clippers are cursed. They will never get out of the second round, I don't care who's on the roster.", ""),
    ("Jordan would average 50 in today's league. The defense now is a joke compared to what he played against.", "era comparison, no real support → hot_take"),
    ("Donovan Mitchell is a stat machine who can't win a playoff series. Great numbers, zero deep runs, every year.", ""),
    ("The Pacers are a fun regular-season team that gets exposed in May. Pretty offense, no defense, no chance.", ""),
    ("Brunson is going to win MVP and it'll be the worst MVP pick of the decade. Knicks media hype, nothing more.", ""),
    ("Kyrie is the most talented guard ever. Pure handles and shotmaking, nobody in history could match it.", ""),
    ("The Suns are the biggest disappointment in NBA history. Three stars and they can't even make noise, pathetic.", ""),
    ("Chet is going to be a perennial DPOY. Already the best defensive big in the league, easily.", ""),
    ("Cooper Flagg is going to bust. Too much hype for a guy who hasn't done anything at the NBA level yet.", ""),
    ("The Cavs will never win with Mitchell and Garland together. Two small guards, no defense, doomed roster.", ""),
    ("Paolo Banchero is already a top-15 player. The leap he made puts him ahead of half the All-NBA guys.", ""),
    ("Russell Westbrook is the most overrated player of the 2010s. Triple-doubles that never translated to winning.", ""),
    ("The Timberwolves blew it trading away their future. They'll regret that deal for the next ten years, watch.", ""),
    ("Victor is going to break every defensive record in the book. He's a cheat code the league can't handle.", ""),
    ("Devin Booker is a top-5 player and it's criminal he doesn't get the respect. Phoenix's record is the problem.", ""),
    ("The Mavs are a one-and-done team every year as long as Luka refuses to play any defense at all.", ""),
    ("Scottie Barnes is the most overrated young player in the league. Empty triple-doubles on a tanking team.", ""),
    ("OKC's whole roster is overrated because they feast on a weak schedule. Put them in the East gauntlet and watch.", ""),
    ("Jimmy Butler only shows up in the playoffs because he coasts all regular season. The guy is a part-time star.", ""),
    ("The Bucks made a huge mistake trading for Dame. They're worse now and everyone's too proud to admit it.", ""),
    ("Tyrese Maxey is going to be a top-5 guard within two years, and it won't even be a debate by then.", ""),
    ("The Lakers should blow it all up. This core has zero chance and they're wasting whatever LeBron has left.", ""),
    ("Karl-Anthony Towns is a fraud center who plays like a guard and rebounds like one too. Total liability.", ""),
    ("Shai is going to win the next three MVPs in a row. Nobody else in the league is even on his tier right now.", ""),
    ("De'Aaron Fox is the fastest player ever but the least clutch superstar in the league. Pure regular-season guy.", "internally contradictory bold claim → hot_take"),
    ("The Celtics only won because the entire East was hurt. Asterisk title, everybody knows it deep down.", ""),
    ("Jaylen Brown is better than Tatum and it's not close. The Finals MVP proved who the real dog is in Boston.", ""),
    ("Wemby is already better than every center in the league. Year two and he's lapping guys who've been All-Stars.", ""),
    ("The Nuggets are going to fall off a cliff the second Jokic's prime ends. No plan B, no young core, nothing.", ""),
    ("Paul George is a choke artist. Different team, same playoff disappearance, year after year after year.", ""),
    ("The Rockets are a fringe play-in team pretending to be contenders. All hype, no substance on that roster.", ""),
    ("Cade Cunningham is the most overrated number-one pick in years. Losing record and people call him a star?", ""),
    ("Steph Curry is the only reason the three-point era exists and that makes him bigger than MJ for the sport.", ""),
    ("The Magic's offense is so bad they'll never be a real threat, no matter how good the defense gets. Capped.", ""),
    ("Bronny is only in the league because of his dad and everyone is too scared to just say it out loud.", ""),
    ("LaMelo Ball is the most overrated guard in the league. Flashy stats, zero winning, terrible defender.", ""),
    ("The Warriors should've traded Steph two years ago. They're wasting the back end of his career on a bad roster.", ""),
    ("Jalen Williams is a future MVP. Most people haven't caught on yet but he's the real engine in OKC, not Shai.", ""),
    ("The entire 2004 Pistons would get cooked by any average modern team. The game has just passed that style by.", ""),
    ("Domantas Sabonis is an empty-stats rebounding machine who gets played off the floor every single playoff series.", ""),
    ("The Knicks are the most overrated team in the league. Good regular-season record, zero shot at a title.", ""),
    ("Joel Embiid is the most talented player alive and also the biggest playoff letdown alive. Both can be true.", "bold double-claim, no evidence → hot_take"),
    ("Anthony Edwards is already better than Kobe was at the same age and people aren't ready for that conversation.", ""),
]

REACTION = [
    ("WHAT A SHOT. I'm shaking. That was unreal.", ""),
    ("Nooooo not again. I can't watch this team blow another lead, my heart can't take it.", ""),
    ("LETS GOOOOO!!! Game 7 baby!!! I'm losing my mind right now!", ""),
    ("Bro that dunk just ended my whole bloodline. Posterized for life.", ""),
    ("I am in physical pain watching this 4th quarter. Make it stop.", ""),
    ("CHILLS. Absolute chills. That buzzer beater is going in every highlight reel forever.", ""),
    ("Why do I even support this franchise. Every year the same heartbreak.", ""),
    ("OH MY GOD HE DIDN'T. That crossover was disrespectful. I gasped out loud.", ""),
    ("crying in the club rn, we actually won a playoff series", ""),
    ("That foul call is INSANE. I'm so mad I could throw my remote through the TV.", ""),
    ("Goosebumps. The whole arena just erupted and so did my living room.", ""),
    ("I have never been more stressed in my life. This game is taking years off me.", ""),
    ("HE CALLED GAME!!! I jumped so high I hit the ceiling fan, totally worth it.", ""),
    ("man this is so depressing. another season down the drain. i need a minute.", ""),
    ("THAT BLOCK. THAT BLOCK. I screamed so loud my neighbors knocked on the wall.", ""),
    ("I'm done. I literally can't. We had it in the bag and threw it away. Heartbroken.", ""),
    ("YESSIR!!! 30 footer in his face!!! get this man the MVP right now!!!", ""),
    ("My hands are sweating I'm so nervous. Two minutes left and I can't breathe.", ""),
    ("Did that REALLY just happen?? I'm in shock. Rewatching it for the tenth time.", ""),
    ("Worst loss of the season. I'm logging off, see you all next game if I survive.", ""),
    ("THE ROOF JUST CAME OFF. What a finish. I'm hoarse from screaming.", ""),
    ("absolutely heartbroken. nothing else to say. just gutted.", ""),
    ("LMAOOO he just sent that man into the third row. I can't stop laughing.", ""),
    ("I'm so happy I could cry. We finally beat them. FINALLY.", ""),
    ("Stop it I can't take this anymore. Why is every game a heart attack with this team.", ""),
    ("WE ARE GOING TO THE FINALS. I'M NOT OKAY. I'M SO NOT OKAY.", ""),
    ("That was the most beautiful possession I've ever seen. Chef's kiss. No notes.", ""),
    (" refs just handed them the game. unreal. i'm fuming.", ""),
    ("I LOVE THIS TEAM SO MUCH RIGHT NOW. What a comeback!!!", ""),
    ("ugh. just ugh. i don't even have words. terrible night to be a fan.", ""),
    ("HE HIT IT FROM THE LOGO ARE YOU KIDDING ME. I lost my mind.", ""),
    ("My whole apartment is shaking from how loud I just yelled. WHAT A GAME.", ""),
    ("Genuinely about to cry. That was the worst officiating I've seen in years.", ""),
    ("THE COMEBACK IS REAL. Down 20 and we're tied!!! I'm sprinting around my house!!!", ""),
    ("nah this hurts different. we were RIGHT there. so close.", ""),
    ("ELITE. That last possession was pure art. I'm framing it.", ""),
    ("I can't feel my hands. Overtime. Why do they do this to us every single time.", ""),
    ("BANG!!! Game over!!! Goodnight everybody!!! What a way to win!!!", ""),
    ("so deflated right now. thought this was our year. guess not.", ""),
    ("OH HE GOT COOOOKED. That ankle is still on the floor somewhere. Brutal.", ""),
    ("I am ELATED. Best win of the season hands down. Going to bed happy for once.", ""),
    ("this is unwatchable. i'm muting the broadcast and just suffering in silence.", ""),
    ("WHAT IS HAPPENING. Triple OT. My heart is going to give out, I swear.", ""),
    ("Tears in my eyes. That's our guy. What a moment for the franchise.", ""),
    ("i hate it here. every. single. year. the same collapse.", ""),
    ("HE WINDMILLED ON A FAST BREAK IN A PLAYOFF GAME. I BLACKED OUT.", ""),
    ("I'm physically ill watching us miss every free throw. Just make them please.", ""),
    ("LETS GO BABY!!! Sweep!!! On to the next round!!! I'm so hyped!!!", ""),
    ("devastated doesn't even cover it. i need to lie down.", ""),
    ("That alley-oop just made my entire week. Replay it forever. Insane connection.", ""),
    ("nope. not doing this tonight. blew a 15 point lead. i'm out, peace.", ""),
    ("THE BENCH WENT NUTS AND SO DID I. What an and-one to take the lead!!!", ""),
    ("Im literally speechless. Greatest game I've ever watched live. Wow.", ""),
    ("so so so frustrating. how do you lose that game. how.", ""),
    ("HE SAVED THE BALL AND HIT THE THREE. I have never screamed louder in my life.", ""),
    ("Pure joy right now. Doesn't matter what happens next, tonight was special.", ""),
    ("we are NOT okay as a fanbase after that ending. brutal. just brutal.", ""),
    ("THAT WAS FILTHY. He broke the guy's ankles and casually hit the three. Cold.", ""),
    ("I jumped off my couch and scared my dog. WHAT A BUZZER BEATER.", ""),
    ("gutted. completely gutted. that's the season. nothing left to say.", ""),
    ("THE CROWD. THE NOISE. THE MOMENT. I got chills through the TV. Unbelievable.", ""),
    ("can't believe i stayed up for this loss. i'm so done. goodnight.", ""),
    ("HE DID IT AGAIN. Clutch gene activated. I'm jumping up and down right now!!!", ""),
    ("My heart sank when that shot went in. Worst feeling. We were so close.", ""),
    ("WE WON WE WON WE WON. I'm calling everyone I know right now. INCREDIBLE.", ""),
    ("this team is going to be the death of me. i can't keep doing this every night.", ""),
    ("OH THAT'S NASTY. Behind the back into the stepback three. I'm deceased.", ""),
    ("Pure elation. That comeback restored my faith in this entire franchise.", ""),
    ("i'm numb. that's all. just numb after watching that collapse.", ""),
    ("THE ARENA IS SHAKING AND SO AM I. Game 7 overtime, I cannot handle this!!!", ""),
    ("Couldn't be happier. What a gritty win. This team has heart, man. Love it.", ""),
    ("absolutely sick to my stomach. we choked. plain and simple. i'm devastated.", ""),
    ("HE POSTERIZED THE WHOLE TEAM. I rewound it twenty times. Still can't believe it.", ""),
    ("So nervous I had to leave the room for the last possession. Couldn't even watch.", ""),
]

# ── Overlap set ────────────────────────────────────────────────────────────
# Deliberately breaks the length<->label correlation so the model cannot win
# by learning "long == analysis, short == reaction". Short-but-evidence-dense
# analysis, and long rambling hot_takes / reactions. This is what keeps the task
# honest (see README error analysis).
ANALYSIS += [
    ("Gobert in drop gives up 42% from midrange — that's the whole scheme flaw in one number.", "short analysis, breaks length proxy"),
    ("Tatum shoots 12% worse going left. Force him left, it works every series.", "short analysis"),
    ("Boston's net rating with White on the floor is +14. He's the real swing guy.", "short analysis"),
    ("Wemby's on/off defensive rating is -9 already. The rim protection is elite.", "short analysis"),
    ("Sabonis leads the league in points per screen. That detail is the whole offense.", "short analysis"),
    ("Brunson gets hunted in the pick-and-roll every series — 1.1 PPP against his switches.", "short analysis"),
    ("Curry draws two defenders 90% of the time off one screen. That's the entire offense.", "short analysis"),
    ("OKC's rim FG% allowed is top 3. Chet changed their whole defensive ceiling.", "short analysis"),
    ("Embiid's free-throw rate is top 3 in the league. That's free, repeatable scoring.", "short analysis"),
    ("Haliburton's assist-to-turnover ratio is elite. The decision-making is the value, not the flash.", "short analysis"),
]
HOT_TAKE += [
    ("I've been saying this for years and nobody listens, but the entire idea that Tatum is a top-five player is a complete media fabrication and one day everyone is going to look back and feel embarrassed they ever believed it.", "long hot_take, no evidence"),
    ("Everyone wants to crown the Thunder already but I'm telling you right now, mark my words, they are going to flame out the second they hit real adversity because that whole roster has never been tested and they're soft when it actually counts.", "long hot_take"),
    ("People are going to hate this but I genuinely believe if you took every superstar in the league today and dropped them into the 90s they would get bullied off the court and most of them wouldn't even make an all-star team.", "long hot_take, era comparison no support"),
    ("I'll die on this hill, the Lakers are the most overrated franchise in all of sports and the only reason anybody pretends they're relevant is media bias and nostalgia, the actual product on the floor has been garbage for years now.", "long hot_take"),
    ("Honestly the more I watch this league the more convinced I am that load management has completely ruined the regular season and turned every single superstar into a part-time player who only bothers to try when the playoff cameras are on.", "long hot_take"),
    ("Call me crazy but I think Wemby is going to be the most dominant player we have ever seen and in ten years the entire greatest-of-all-time conversation is going to start and end with his name and it won't even be a real debate.", "long hot_take"),
    ("The way people talk about the Celtics like they're some unbeatable dynasty is genuinely delusional, they got every break imaginable last year and the second they run into real competition the whole thing is going to come crashing down.", "long hot_take"),
    ("I'm so tired of the SGA hype, the guy gets every call in the book and if the refs actually let him play like everyone else he'd be a fringe all-star instead of this fake MVP candidate that everyone keeps shoving down our throats.", "long hot_take with decorative complaint"),
    ("Nobody wants to say it out loud but the level of basketball in this era is the worst it has ever been, guys can't shoot a midrange, can't post up, can't defend anybody, it's all threes and layups and people act like that's some evolution.", "long hot_take"),
    ("Mark my words, this whole Wolves core is going to be broken up within two years and everyone is going to pretend they saw it coming, because that's what always happens with overhyped teams that never actually win anything important.", "long hot_take"),
]
REACTION += [
    ("I genuinely cannot believe what I just watched, my hands are still shaking, I've been a fan for twenty years and that is hands down the single greatest finish I have ever seen in my entire life, I'm crying actual tears right now.", "long reaction, no argument"),
    ("Oh my god oh my god oh my god I am running around my living room screaming my head off, my neighbors definitely think something is wrong with me, I have never been this happy about a single regular season game in my whole life.", "long reaction"),
    ("I am completely and utterly devastated right now, I don't even have the words, we had this game won and to lose it like that in the final seconds is the most painful thing I've experienced as a fan and I genuinely feel sick to my stomach.", "long reaction"),
    ("My heart is pounding out of my chest, I had to pause the game three separate times because I physically could not handle the stress, and when that final shot went in I jumped so high I knocked a picture frame off the wall, so worth it.", "long reaction"),
    ("I can't stop replaying it, that was so disrespectful, he broke the guy's ankles and then casually hit the three and stared down their bench, I have watched it probably fifty times now and I'm still losing my mind every single time I do.", "long reaction"),
    ("Honestly I'm just numb right now, I don't even feel angry anymore, just this hollow empty feeling because we do this exact thing every single year and I keep coming back for more punishment and I have no idea why I do this to myself.", "long reaction"),
    ("THE BUILDING IS SHAKING, the crowd is going absolutely insane, I'm watching from my couch at home and I have full body goosebumps, my dog won't stop barking because I won't stop screaming, this is exactly why I love this sport so much.", "long reaction"),
    ("I have never felt so many emotions in two hours of my life, we were down twenty, then we were up five, then it was tied again, my stomach was in knots the whole time and now that it's finally over I just feel completely drained.", "long reaction"),
    ("I am sprinting around my apartment, I already called my brother, I called my dad, I'm texting everyone I have ever met in my life, WE ACTUALLY DID IT, I have waited my entire life for this exact moment and I am so not okay right now.", "long reaction"),
    ("I'm sitting here in total stunned silence, I genuinely don't even know how to process what just happened, that comeback came out of absolutely nowhere and now my hands are shaking and my voice is completely gone and I won't sleep tonight.", "long reaction"),
]

# ── Hard / ambiguous set ───────────────────────────────────────────────────
# These deliberately blur the analysis<->hot_take boundary (the canonical hard
# case from the spec) so the model can't win on surface lexical tells alone.
# Each is labeled by the planning.md decision rule, NOT by how it "looks".
HOT_TAKE += [
    # decorative / cherry-picked stat used for effect, conclusion-first → hot_take
    ("LeBron is washed, he's shooting like 25% from three this month, it's clearly over for him at this point.", "decorative small-sample stat → hot_take (looks like analysis)"),
    ("Tatum is a fraud, the dude shot 5-for-19 in that one elimination game and that tells you everything you need to know.", "one cherry-picked game → hot_take"),
    ("The Thunder are overrated, they're like 2-and-8 against the other top teams, paper tigers padding their record on cupcakes.", "vague stat for effect → hot_take"),
    ("Jokic's stats are empty, triple-doubles in garbage time, the Nuggets are nothing without him so how good is he really.", "stat dismissed, no reasoning → hot_take"),
    ("Embiid averages 30 but it doesn't matter because he disappears in round two every single year, fraud MVP, soft as they come.", "stat used to dismiss → hot_take"),
    ("SGA only scores because he shoots a hundred free throws a game, take those away and he's barely an all-star, total ref merchant.", "exaggerated decorative stat → hot_take"),
    ("Luka is a stat-padder, 30 a night on a .500 team means nothing, empty calories, he'll never win a thing playing zero defense.", "stat dismissed → hot_take"),
    ("Giannis shoots 60% but it's all dunks, give me a skilled half-court scorer in a playoff series over him any day of the week.", "stat decorative → hot_take"),
    ("Curry's numbers are down a couple points and the Warriors are mid, the dynasty has been dead for ages, people just won't admit it.", "vague stat → hot_take"),
    ("Trae has like a negative defensive rating or whatever, he literally loses you games single-handedly every single night, unplayable.", "decorative stat reference → hot_take"),
]
ANALYSIS += [
    # real evidence, but framed contrarian / terse / emotional → still analysis
    ("Hot-take police incoming, but the numbers back it: Tatum's on/off is +12 and the offense craters without him. That's a number one.", "looks like a take, real on/off evidence → analysis"),
    ("I know everyone hates the SGA free throws but he's 3rd in the league in drives and shoots 54% on them — the contact is real, refs call what happens.", "defends with specific evidence → analysis"),
    ("People call Jokic empty stats, but his on/off is +15 and Denver goes from a 60-win team to a lottery team without him. That IS the value.", "rebuts a take with evidence → analysis"),
    ("Yeah Luka plays no defense, but he generates 1.18 points per possession as the pick-and-roll handler, which more than covers what he gives up. The math works.", "concedes then evidences → analysis"),
    ("Brutal to admit as a fan, but we lose because our bench net rating is -11. The starters are fine — the non-star minutes are the entire problem.", "emotional framing + real stat → analysis"),
    ("Everyone's overreacting to one bad game. Over the full season his pull-up three is 38% on seven attempts a night — that's a good shot regardless of last night.", "cites real efficiency to rebut → analysis"),
    ("Unpopular, but Gobert is worth it defensively: opponents shoot 9% worse at the rim with him on the floor and the defense is 8 points better. The eye test misses that.", "real evidence behind contrarian claim → analysis"),
    ("Call it cope if you want, but the film is clear — they keep switching Brunson onto the roll man and giving up 1.1 PPP. It's a personnel problem, not effort.", "film evidence, defensive framing → analysis"),
    ("I'll get downvoted but the math says Embiid's post-ups are efficient — 1.05 PPP including the kickouts. Doubling him genuinely doesn't work as well as people claim.", "real stat, contrarian framing → analysis"),
]
REACTION += [
    # contains a mild evaluative word but is dominated by raw emotion → reaction
    ("That was the worst call I have ever seen in my life, I am absolutely livid, how is that not a foul, the refs robbed us blind tonight.", "complaint but pure emotion → reaction"),
    ("Our defense is so bad it is actually physically painful to watch, I can't do this anymore, I'm so unbelievably frustrated right now.", "mild claim, venting → reaction"),
    ("Watching him struggle out there genuinely breaks my heart, I can't take it, somebody turn it off, I'm done for the night, I'm out.", "emotion-dominant → reaction"),
    ("We are SO back, I never doubted this team for a second, okay maybe I doubted them a little, but WHAT A WIN, I am euphoric right now!!!", "mild claim + euphoria → reaction"),
    ("I am so done with this coaching, that timeout was insane, I'm furious, why do we always do this to ourselves, heartbreaking loss.", "complaint but venting → reaction"),
    ("Best player on the planet right now and I don't even care if that's recency bias, that performance had me on my feet screaming my lungs out!!!", "claim but hype-dominant → reaction"),
    ("I can't believe we lost that, we were up by fifteen, I'm sitting here in stunned silence, this is the most deflated I've felt all year.", "emotion-dominant → reaction"),
    ("He is HIM, that's all I have to say, I am out of my seat, my voice is gone, that was the most electric thing I've seen all season!!!", "mild claim + hype → reaction"),
    ("Honestly might be the worst team I've ever rooted for and it still hurts this much, why do I keep watching, I'm miserable tonight.", "evaluative but venting → reaction"),
]

ROWS = (
    [(t, "analysis", n) for t, n in ANALYSIS]
    + [(t, "hot_take", n) for t, n in HOT_TAKE]
    + [(t, "reaction", n) for t, n in REACTION]
)


def main():
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = os.path.join(here, "data", "takemeter_dataset.csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["text", "label", "notes"])
        w.writerows(ROWS)
    from collections import Counter
    counts = Counter(r[1] for r in ROWS)
    print(f"Wrote {len(ROWS)} examples to {out}")
    for lab, c in counts.most_common():
        print(f"  {lab:10s} {c:3d}  ({c/len(ROWS)*100:.1f}%)")


if __name__ == "__main__":
    main()

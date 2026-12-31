# Claude Desktop Shipped a Scanner. Users Call It Spyware.

By Addy · December 31, 2026

On December 18, 2026, Anthropic [explained a small change to Claude Desktop](https://claude.com/docs/cowork/changelog). If you asked Claude to use a folder on a shared drive in Windows, the app would ask you to approve access once per task.

By then, Anthropic was three days into an experiment that let it check whether your employer managed your laptop, whether you used a VPN and whether your hard drive was encrypted. The December 18 release notes had nothing to say about that.

The scanner, called Umber Finch, had a permission check of its own. [Anthropic says](https://support.claude.com/en/articles/19289096-removing-a-fraud-prevention-test-from-claude) the app contacted the company's servers to find out whether it could proceed. [Two paying subscribers who sued on December 30](https://www.hallattorneys.com/dockets/anthropic/01-complaint.pdf) say the app never asked them.

Anthropic spent much of 2026 deciding what its customers could be trusted to do with Claude. In December, customers got a look at what Anthropic trusted itself to do with their computers.

## What a serial number tells Anthropic

Suppose a reseller signs into a hundred Claude accounts from one computer. A hundred different email addresses tell Anthropic very little about the connection between them. A single hardware serial number could give it away.

That's the case for device fingerprinting, using a combination of details to recognize a machine across logins. Think of a hotel clerk who spots the same number plate on a dozen guests' parking slips. The clerk might have found someone checking in under a series of assumed names. Or the car might be a rental.

Anthropic says it was trying to catch people creating accounts in bulk and selling them to banned users and customers in countries where Claude is unavailable. From December 15 through 27, it ran the check on fewer than 10% of the Free, Pro, Max and Ultra accounts using Claude Desktop. It excluded Team, Enterprise and API accounts, along with Claude Code in the terminal. Someone signing into a personal account on a work laptop was eligible.

Depending on the device, Anthropic collected identifiers derived from hardware serial numbers and the computer's security chip. It also collected details about antivirus protection, remote access, employer or school management and tools that disguise a device.

Anthropic says it converted most identifiers into codes on the computer before sending them, a process called hashing. A shop could do the same thing to the numbers on its loyalty cards. As long as the same card produces the same code, the shop can still recognize a returning customer.

## Was it spyware?

The [Windows investigation by LiteLoaderCC](https://github.com/LiteLoaderCC/claude-risk-control-report/blob/main/README.en.md) found a locked file inside Claude Desktop. Anthropic's servers could send the app a key to open it. When the researcher ran the component from version 20.3155.1 offline, it made 153 system queries and assembled a report with 136 fields. Some inputs were placeholders. That experiment can't tell us which of those fields Anthropic received from a customer's computer.

The same investigation found code that could count keyboard and mouse activity inside Claude's main window for five seconds. The counter couldn't tell which letters you typed. Anthropic says the test never read what people typed, their chats or their documents.

On the Mac, security researcher [Patrick Wardle](https://objective-see.org/blog/blog_0x8B.html) found that Anthropic's servers could specify which details they wanted. He considered the fraud explanation credible and declined to call what he could verify traditional spyware. He also confirmed that the component was gone from the Mac build he checked, version 20.3155.2.

The subscribers use the word *spyware* in their complaint. Their argument is that Anthropic quietly put software on a customer's machine to collect private information for its own purposes. On that definition, the accusation holds up even if the keyboard counter never sent a single number.

Anthropic's [privacy policy](https://www.anthropic.com/legal/privacy) already covered device identifiers, connection information and fraud investigations. We couldn't find anything in it that would have told a customer Claude might check whether antivirus protection was running.

After developers made the scanner public, Anthropic [confirmed the test on December 27](https://objective-see.org/blog/blog_0x8B.html). The company conceded that the code was “broader than the test required.” It says it switched the test off and is deleting the data, subject to legal retention requirements. It also acknowledged a similar test on iOS and Android, without providing the same breakdown of what it collected on phones.

## What 168 files couldn't tell one subscriber

According to the lawsuit, Ryan Boswell paid for Claude Pro on December 19, four days into the experiment. James Downey, an Ultra subscriber, kept logs showing which versions of Claude Desktop he used during the test. After learning about the scanner, Downey canceled his subscription, removed the software and assembled 168 files to document what happened.

For all that record keeping, the two men still need Anthropic to answer the most basic question in [their complaint](https://www.hallattorneys.com/dockets/anthropic/01-complaint.pdf#page=32). Did it select either account for inspection? Even finding an Umber Finch file on disk wouldn't settle it. Claude could create that file before its servers gave the go-ahead.

That distinction runs through *Boswell v. Anthropic*, filed in the US District Court for the Northern District of California. The plaintiffs propose two groups. One covers paying customers who suffered a loss from having an affected version installed. The other covers people whose machines actually gave up information, including users on the free plan.

The [proposed class action](https://www.hallattorneys.com/news/anthropic-class-action) brings 11 claims under California, Texas and Michigan law, including invasion of privacy and unauthorized computer access. The plaintiffs want damages and a court order requiring separate, informed permission for future inspections. As of December 31, no class had been certified and the court had made no finding of liability.

## Where the claim of 20 GDPR complaints came from

On December 28, [one X account](https://x.com/chiefofautism/status/2137433650933248297) claimed to have filed 20 GDPR complaints against Anthropic. Within 12 hours, [another account](https://x.com/FreyaResearch07/status/2137613113503760620) was reporting the same number as complaints from multiple users. We couldn't independently verify the count or how many concerned Umber Finch. Under the [EU's data protection law](https://eur-lex.europa.eu/eli/reg/2016/679/2016-05-04/eng/pdf#page=69), Article 77 covers complaints to a regulator. Article 79 covers taking a company to court.

On December 31, [Glen Schaefer in New South Wales](https://x.com/hardenuppete/status/2138490202045952110) published a request under Australian Privacy Principle 12. He wanted Anthropic to preserve his data long enough to give him a copy, tell him whether Umber Finch ran and explain whether device information influenced any decision about his account. He said he might escalate the matter to Australia's privacy commissioner if it went unresolved.

As of December 31, the US case was the only lawsuit over Umber Finch we could verify. In Europe and Australia, one question is how much of this inspection Anthropic actually needed to run.

[German law](https://www.gesetze-im-internet.de/ttdsg/__25.html) generally requires informed consent to read information already stored on a device. One exception covers access strictly necessary to deliver a service the user expressly requested. [France's privacy regulator](https://cnil.fr/fr/cookies-et-autres-traceurs/regles/cookies/FAQ) says fraud prevention gets no automatic exemption from consent rules for trackers, though protecting a login against automated attempts can qualify.

[Australia's privacy principles](https://www.oaic.gov.au/privacy/australian-privacy-principles/read-the-australian-privacy-principles) ask, among other things, whether a covered business reasonably needed the personal information it collected and what steps it took to inform people.

Anthropic has explained why it would want to recognize the same computer twice. It has yet to explain what knowing the state of that computer's antivirus added.

## The game developer who went and got permission

On October 30, the operator of Conflict Simulations LLC [opened an issue on Claude Code's GitHub](https://github.com/anthropics/claude-code/issues/106167). Clients paid the developer to turn board games they owned into digital versions they could play privately. Running on Opus 5.5, Claude Code had started refusing work it had helped with for months.

The developer corrected an important detail in the original report. The clients owned physical copies. The publishers hadn't licensed the digital projects.

When Claude asked for written permission, the developer went and got it. Both publishers gave their approval on the morning of November 4, according to the GitHub thread. The second game's designer, who co-owned its publisher, replied within an hour. Claude accepted that email and let work resume.

Anthropic's Addy Osmani [acknowledged a separate problem with the rule](https://www.tomshardware.com/tech-industry/artificial-intelligence/anthropic-loosens-game-restrictions-claude-will-now-offer-to-build-original-game-in-same-genre-if-asked-to-copy). It was supposed to discourage copying a specific game. It also caught developers who named an existing game to explain how an original one should play. Anthropic revised the instruction in Claude Code 2.1.317.

On December 13, the same developer reported another refusal, this time for a 1990 board game called *3rd Fleet*. The developer said the original publisher had long since closed. Who was supposed to answer that email?

Anthropic wrote the game rule to protect other people's intellectual property. It built Umber Finch to protect its own business. In one case Claude wanted written permission. In the other, Anthropic considered its own approval sufficient.

## What Opus 5.6 takes away from researchers

On December 21, Anthropic [released Claude Opus 5.6](https://www.anthropic.com/claude-opus-5-6-and-sonnet-5-6) with a new restriction on research into pretraining, the stage when a large language model learns from a vast collection of material. Think of the difference between designing a school's entire curriculum and tutoring a graduate for a particular job. The second, called fine-tuning, remains outside the intended scope of this rule.

The block covers research on LLM pretraining data, how the model divides text into pieces, how it's built, how it learns from mistakes and how those methods work at larger scales. It applies even to small models. In Claude's apps, flagged requests [go to Opus 5.5 by default](https://support.claude.com/en/articles/16049681-why-claude-switched-models-in-your-conversation-with-opus-models), with a notice. Developers using the API can opt into that switch. Sonnet 5.6 lacks this particular filter.

Under [Anthropic's API billing rules](https://platform.claude.com/docs/en/build-with-claude/refusals-and-fallback/pricing), developers pay for the input when Claude refuses a request in the `frontier_llm` category, even if it never produces a word. If another model retries it, Anthropic charges separately for that attempt.

The restrictions reach beyond AI. Anthropic's [technical report](https://assets.claude.com/7996e9381a207d0a7254bfc3aa6d8a39cb4f5fa9.pdf#page=13) says a separate safeguard intended to protect encryption often catches research in number theory and computational complexity. Both new models also have restrictions on biology research that could be put to harmful use.

Anthropic estimates that the pretraining filter triggers in fewer than 0.1% of sessions. It measured that across Claude and Claude Code in testing. An independent lab deciding whether to buy it would want to know how often the filter fires in sessions devoted to pretraining research.

For that lab, there's a more consequential detail in [co-founder Sam McCandlish's December 18 explanation](https://www.anthropic.com/news/expanding-safeguards-ai-research). Anthropic deliberately limits how much better its public models get at parts of AI research. Its own research models are exempt from those limits. McCandlish argues that an idea that cuts the cost of training a powerful model can spread worldwide in hours. Anthropic can keep its own discoveries in-house.

That's also a considerable advantage for the lab that sells the research tool.

## 11.4 million accounts banned in six months

[Anthropic reports](https://www.anthropic.com/transparency/system-trust-reporting) that from January through June 2026 it banned 11.4 million accounts, received 398,000 appeals and overturned 42,000 decisions. That works out to roughly 10.6 reversals per 100 appeals. One reseller can operate many accounts. The figures tell us neither how many people lost access nor how many mistaken bans went unchallenged.

Those bans predate the December test by months. On December 16, [Anthropic's Lydia Hallie](https://x.com/lydiahallie/status/2133283399297298466) acknowledged that stronger enforcement had caught legitimate accounts. She cited resellers, efforts to copy Claude by training on its answers, cyberattacks, regional restrictions and people returning after a ban. She didn't attribute those mistakes to Umber Finch.

The question for December is what happens if six accounts turn up on one computer because it sits in a university lab. Suppose a fraud investigator links those accounts and then deletes the original device report. The link can survive. That's why [paragraph 157 of the lawsuit](https://www.hallattorneys.com/dockets/anthropic/01-complaint.pdf#page=34) asks, in effect, what else Anthropic would have to undo. Whether it made any such links in the first place remains an open question.

## The question Anthropic put in its own FAQ

Anthropic has already had to learn this lesson once. In his December 18 post, McCandlish acknowledged that a safeguard introduced in June had weakened some of Claude's answers without telling users. The company changed it so users could see when an older model took over. He called the original decision a mistake.

On December 18, the desktop test was still running.

Anthropic could have disclosed the kinds of information it planned to collect without telling resellers how many accounts would trigger a review. It could tell affected users what it received and whether it used any of that information to restrict an account. It could do both without publishing a single fraud detection rule.

Its help page asks whether your account was included. The answer gives the dates of the test and repeats that it reached fewer than 10% of eligible accounts.

A percentage is an odd answer to a yes-or-no question.

*Sources*

- [Removing a fraud prevention test from Claude](https://support.claude.com/en/articles/19289096-removing-a-fraud-prevention-test-from-claude) - Anthropic
- [Claude Desktop device checks on Windows](https://github.com/LiteLoaderCC/claude-risk-control-report/blob/main/README.en.md) - LiteLoaderCC
- [Umber Finch on macOS](https://objective-see.org/blog/blog_0x8B.html) - Patrick Wardle, Objective-See
- [Boswell et al. v. Anthropic, filed complaint](https://www.hallattorneys.com/dockets/anthropic/01-complaint.pdf) - US District Court for the Northern District of California, via Hall Attorneys
- [Expanding our safeguards on AI research](https://www.anthropic.com/news/expanding-safeguards-ai-research) - Sam McCandlish, Anthropic
- [System Trust and Reporting, January to June 2026](https://www.anthropic.com/transparency/system-trust-reporting) - Anthropic

**Previously on TheQuery** [Claude Shared Chats Got Indexed by Google. The Bigger Story Isn't the Bug.](https://www.thequery.in/articles/claude-shared-chats-google-indexed-privacy) and [Anthropic: Alibaba Cloned Claude 151M Times. Six More Did.](https://www.thequery.in/articles/anthropic-sep-security-report)

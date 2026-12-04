-- Publish the encryption standards article with its sources and related articles.
WITH article_body AS (
  SELECT $encryption_standards_body$On November 30, 2026, Palo Alto Networks closed up 10.1 percent and Cloudflare closed up 11.8 percent. The trigger was a rumor that a frontier AI lab may have cracked 2048-bit RSA, the math behind much of online banking. It had not. The papers that appeared that night were about something else: the lattice mathematics under the standards built to replace RSA.

The rumor was wrong. The question under it is fair. Across 2026, published estimates of the quantum machine needed to break RSA and elliptic curves fell by roughly an order of magnitude, the United States attached a 2030 deadline to its most sensitive systems, and the math beneath the replacement standards drew a new theoretical attack.

Sorted by layer, the answer is that most of what protects data is not obsolete, one family of algorithms is scheduled to be, and the replacement for that family has a new published attack against its math that, in an outside group's initial assessment, falls far short of breaking the deployed standards. The rest of this piece sorts each claim by who made it, who checked it, and what it would take to matter.

## Three Layers, Three Different Answers

"Encryption standards" bundles three jobs that fail in different ways.

Bulk encryption is the symmetric layer: AES for scrambling data, SHA-2 and SHA-3 for fingerprints. A quantum computer running Grover's algorithm can search for a key faster than a classical one, but only by a square-root factor. Picture a thief who needs only the square root of the usual number of tries on a combination lock. Against a long enough combination, both thieves lose. NIST's transition report, IR 8547, says it does not expect to move away from its symmetric standards as part of the post-quantum migration. The items in this layer that do carry dates are old for classical reasons. A few symmetric standards at the 112-bit level are disallowed in 2030, and SHA-1, which the report rates below 80 bits of collision strength, is disallowed in FIPS-validated modules after 2030.

Key establishment is the handshake where two machines agree on a secret across a public wire. RSA key transport, Diffie-Hellman and elliptic-curve Diffie-Hellman all live here, and all fall to Shor's algorithm on a large enough quantum computer. This layer carries the "harvest now, decrypt later" risk. It works like photocopying sealed letters in 2026 and keeping them in a drawer until lockpicking improves. For data that must stay secret into the 2030s, the exposure begins when the traffic is captured, not when the machine arrives.

Signatures prove who sent something: RSA, ECDSA and EdDSA. A signature works like a wax seal, and a forged seal only matters on the day someone can forge one. NIST notes that signatures cannot be harvested the way encrypted traffic can, and that authentication may keep using quantum-vulnerable algorithms until a capable machine exists, at which point it must switch at once. NIST still calls the signature migration urgent, because it is long and needs many parties to move together.

On October 27, 2026, NIST published the final version of IR 8547. All quantum-vulnerable signature and key-establishment algorithms, which includes RSA, ECDSA, EdDSA, Diffie-Hellman and their elliptic-curve variants, are deprecated after 2030 and disallowed after 2035. NIST's definitions matter here. Deprecated means the algorithm may still be used, but the data owner accepts the risk. Disallowed means it can no longer be used to apply protection. Neither word means broken.

## The Estimate Collapse

Shor's algorithm, published in 1994, breaks RSA and elliptic curves on a quantum computer with enough error-corrected qubits. The open question has always been how many is enough. Error correction is why the numbers are large. A logical qubit is a steady one assembled from many unreliable physical qubits, the way a choir holds one note by averaging hundreds of drifting voices. Google's elliptic-curve work compiles two circuits, one under 1,200 logical qubits and one under 1,450, and estimates that either fits on a superconducting machine with fewer than 500,000 physical qubits.

| Estimate | Target | Physical qubits | Runtime | Status |
| --- | --- | --- | --- | --- |
| Gidney and Ekerå (2019) | RSA-2048 | about 20 million | about 8 hours | Peer reviewed, published 2021 |
| Gidney, Google Quantum AI (May 2025) | RSA-2048 | under 1 million | under a week | arXiv paper, Google-reported |
| Iceberg Quantum, Pinnacle (February 2026) | RSA-2048 | about 100,000 | n/a | arXiv paper, startup-reported |
| Google Quantum AI (March 31, 2026) | ECC-256 | under 500,000 | 18 minutes, 9 once primed | White paper, Google-reported, circuits withheld |
| Oratomic, space-efficient (March 2026) | ECC-256 | 10,000 | about 3 years | arXiv paper, not peer reviewed |
| Oratomic, space-efficient (March 2026) | RSA-2048 | 10,000 | about 120 years | arXiv paper, not peer reviewed |
| Oratomic, time-efficient (March 2026) | ECC-256 | 26,000 | 10 days | arXiv paper, not peer reviewed |
| Oratomic, time-efficient (March 2026) | RSA-2048 | 100,000 | 97 days | arXiv paper, not peer reviewed |

The first two rows are as summarized by The Quantum Insider on March 31, 2026. The Google row is from Google's own blog post of the same date, with the runtime figures from Physics World. The Iceberg and Oratomic rows follow Physics World's May 26, 2026 analysis, which gave no runtime for Iceberg, hence n/a. "Primed" means Google's trick of precomputing the half of the attack that depends only on the curve, leaving about nine minutes of work once a specific public key appears.

Two features of the table matter. The direction is consistent: the floor for RSA-2048 moved from tens of millions of physical qubits to about 100,000 through new algorithms and new error-correcting codes, not better chips. The distance to hardware is also large. Google's Willow chip has 105 physical qubits. The largest neutral-atom array, built in 2025, holds 6,100 and had not been used for computation as of Physics World's report. Oratomic's 10,000-qubit design buys its small size with time, three years for one elliptic-curve key and 120 years for one RSA-2048 key. One outside physicist told Physics World that the space-efficient design assumes capabilities each shown separately in academic labs, while the time-efficient one relies on more speculative advances.

Every row also comes from a party with something to sell or build. Google Quantum AI makes quantum hardware and wrote the elliptic-curve estimate. Iceberg is a startup. Oratomic is a hardware startup. Google withheld its circuits and published a zero-knowledge proof, which works like a stamped load rating on a bridge: it certifies the figure without publishing the drawings. That lets readers verify the resource count without seeing how it was reached. None of this makes the numbers false. It makes them vendor-reported estimates of a machine that has not been built.

## The Calendar Moved Before the Machine Did

Executive Order 14412, signed on June 22, 2026, and OMB Memorandum M-26-15, dated June 24, require the federal government's most sensitive systems to adopt post-quantum key establishment by December 31, 2030 and post-quantum signatures by December 31, 2031. The 2035 target from National Security Memorandum 10 still stands for the rest of the federal estate. Agencies must also support TLS 1.3 by January 2, 2030. NIST's report supports those dates and sets its own deprecation schedule for everything else.

The logic is Mosca's theorem, which NIST cites. If data must stay secret for X years, migration takes Y years, and the machine arrives in Z years, then migration has to begin before X plus Y exceeds Z. It is how a traveler picks a departure time for an airport: subtract the drive and the security line from the flight, except that here the flight time is a guess. NIST adds that earlier cryptographic transitions took 10 to 20 years from standard to integration, and it frames the federal deadlines against that history, saying they leave little margin. That is a separate argument from the qubit estimates, and it weakens only if the machine is much further away than the estimates imply.

Vendors moved on their own schedules. Google set 2029 as the deadline for its own migration on March 25, 2026, and Cloudflare followed with a 2029 target on April 7, 2026. Cloudflare's post also reports that the CTO of IBM Quantum Safe, more pessimistic after Google's announcements, cannot rule out quantum attacks on high-value targets as early as 2029. That is one executive's reading, relayed second-hand. Both firms have commercial reasons to favor urgency: Cloudflare sells post-quantum products, and Google sells cloud services and runs the lab behind the elliptic-curve estimate. The federal dates come from agencies that sell nothing, which makes them a cleaner signal than the vendor timelines.

## What Has Actually Migrated

Cloudflare reported on April 7, 2026 that over 65 percent of human traffic to its network was post-quantum encrypted. That measures one network's human traffic, not the internet, and it covers the encryption half of the handshake. Cloudflare says its own work is not done until authentication is upgraded as well, meaning the certificates and signatures that prove identity.

Authentication is the harder migration for reasons NIST spells out. Post-quantum algorithms often have larger keys and different performance profiles, which forces changes in hardware modules and protocols. NIST also warns that some devices cannot have their signature-checking code updated after manufacture, so anything still in service when a capable machine arrives needs quantum-resistant verification built in at the factory. It is a lock cast into the concrete of the door frame.

Google's March 25, 2026 announcement put authentication first. It said the threat to encryption is live through store-now-decrypt-later collection, while signatures are a future threat that must be fixed before a capable machine exists, and it adjusted its threat model to prioritize authentication services. Cloudflare reads that shift as a sign Google considers Q-Day possible as early as 2030. That is Cloudflare's inference, not a statement from Google. Cloudflare's own argument is that if Q-Day is far off, post-quantum authentication adds effort without value, and if it is near, broken authentication is the catastrophic case, since an attacker needs only one trusted vulnerable key.

## The Replacement Took a Dent

On October 26, 2026, OpenAI announced that its system had refuted the Exponential Time Hypothesis, a conjecture that a family of puzzles cannot be solved much faster than by trying nearly every possibility. Think of a map showing that a mountain pass is somewhat shorter than assumed, not that the mountain is gone. Fortune reports the result remains under independent review. The Cryptography Incident Review Group, or CIRG, notes in a footnote that classical, slightly subexponential attacks on structured lattices have been built from it. No independent assessment of those attacks against deployed parameters turned up in the sources reviewed for this piece.

The separate story started on November 16, 2026, when Anthropic shared a set of lattice-cryptography results with several cryptographers. On November 25, Scott Aaronson wrote that he was virtually certain AI labs held bombshells in cryptography. On November 26, the Bank of England's Financial Stability Report warned that frontier AI could be used to exploit cryptographic vulnerabilities. On November 29, Elon Musk replied to an X post suggesting a frontier lab may have cracked RSA-2048 by saying he had heard it from a few people. On November 30 the stocks moved, and that night Anthropic published four theoretical papers, which it said were found with unreleased Claude models. That origin is Anthropic's own account.

The headline claim is a quantum, quasi-polynomial-time algorithm against certain module-lattice problems, including some versions of Ring-LWE and Module-LWE. ML-KEM, the key-establishment standard, and ML-DSA, the signature standard, both rest on module lattices. Picture a grid of points stretching across hundreds of dimensions, where the task is to find the grid point nearest a deliberately smudged target.

CIRG, a newly formed group of 21 cryptographers, published an initial assessment on November 30. Its conclusion is that applied to ML-KEM and ML-DSA, the attack needs vastly more computation than the best earlier attacks, which are already out of reach, and that the scale is "galactic." Even 2^1000 quantum operations would fall far below its cost for the smallest parameter sets, ML-KEM-512 and ML-DSA-44, under assumptions favorable to the attacker. The group calls the significance asymptotic. The speedup applies as each structured component grows, while ML-KEM and ML-DSA reach higher security by adding components of fixed size 256. It is a finding about what happens when a building gets taller by widening every floor, and these standards get taller by adding floors of the same width.

CIRG also says improvements to the attack are reasonable to expect, and the open question is whether they will lower the cost against deployed parameters. Anthropic's own summary calls the results, in Fortune's account, "a limited signal that weaknesses in structured lattices could be found in the future." CIRG adds that Anthropic reported no classical improvement against mainstream lattice systems and no quantum improvement against unstructured lattices, whose theoretical footing its other findings strengthen. One footnote deserves a flag: CIRG says it used AI models to help optimize the attack and estimate its cost. A lab-reported, AI-assisted result is being measured with AI-assisted tools by reviewers who received the material from the lab. That does not make the assessment wrong. As of this writing on December 5, 2026, it is labeled an initial assessment.

The timing drew a charge of self-interest. Anthropic's stock closed up 15.86 percent at $106.45 on November 30, its highest close since its November 19 Nasdaq debut. Fortune notes the stocks had other tailwinds: CrowdStrike announced a revenue milestone, and Anthropic was due to join MSCI indexes on December 1. Ben Recht, who writes the arg min newsletter, called the release a scare campaign around four useless theory papers and said the results never needed an embargo. Aaronson, whom Fortune describes as blamed for much of the frenzy, wrote that labs should either disclose a breakthrough at once or confine it to a few sworn experts, and never let it become an open secret for weeks. CIRG welcomed the research and the responsible disclosure. Those are three readings of one sequence. The stock move and the mathematics are separate events with separate causes, and the CIRG assessment is the better evidence on the mathematics.

There is also the matter of fallbacks. UCL's Steven Murdoch told Reuters that if lattice algorithms proved insecure there would be no obvious replacement. NIST's report lists HQC, a code-based scheme, as the selected alternative to ML-KEM, with its standard still under development, and SLH-DSA, a hash-based signature, already standardized. Backups exist on paper. They are not deployed at scale.

## The Case That This Is Overblown

The strongest version of the skeptic's case runs as follows. Willow has 105 physical qubits against Google's own figure of 500,000. Every estimate rests on assumptions about hardware at a scale no one has built, and the firms issuing them build or sell the answer. The lattice attack needs far more than 2^1000 operations for the smallest parameters. On that reading, 2030 is a procurement calendar rather than a physics forecast.

Most of that is correct. It bears on how early 2030 is, and less on whether to begin, because NIST frames the schedule against the 10 to 20 years that past migrations took, not against a predicted arrival date. On whether migration is premature, CIRG argues that delay would prolong reliance on systems that can be broken with far fewer quantum resources than the new lattice attack requires. Put plainly, the old standards have a cheaper theoretical break than the new ones, even after the new attack.

The response both NIST and CIRG point to is insurance, and they agree on its shape while differing in detail. A hybrid combines two schemes so an intruder must defeat both, like two locks on one door. NIST allows hybrids but calls them expected to be temporary and warns they add complexity and risk. Crypto agility means being able to swap an algorithm without rebuilding the systems around it, a lock that changes without rehanging the door. On parameters the two sources split. NIST's report recommends ML-KEM-768 as the default, while CIRG advises choosing the highest security level each application can support.

## What Obsolete Should Mean

Used carefully, the word covers three different conditions. Broken means an attack exists in practice, as with the collision resistance of SHA-1, which NIST rates below 80 bits. Scheduled means no practical attack exists but a standards body has set a retirement date, as with RSA, ECDSA, EdDSA and Diffie-Hellman, retired in two steps under NIST's final report. Questioned means the math has drawn a published attack that does not yet reach deployed sizes, as with the module lattices under ML-KEM and ML-DSA. AES and SHA-2 are in none of the three categories.

For anyone running systems, the practical order follows from that sorting. Inventory where RSA and elliptic curves live, starting with firmware signing and long-lived keys that cannot be updated in the field. Turn on hybrid key exchange where vendors support it. Build systems that can replace an algorithm without a rewrite. None of these steps depends on any single qubit estimate being right.

RSA has an expiry date. ML-KEM has a watchlist.

**Previously on TheQuery:** [PHP2Shell Postmortem: The Detector Was the Weapon](https://www.thequery.in/articles/php2shell-postmortem-detector-was-the-weapon) and [AI Benchmarks Keep Improving. The Tests Keep Leaking.](https://www.thequery.in/articles/ai-benchmarks-tests-keep-leaking)

**Disclosure:** Claude, the AI model that helped draft this piece, is made by Anthropic, a party to the lattice findings discussed above.$encryption_standards_body$::text AS body,
    DATE '2026-12-05' AS publication_date
)
INSERT INTO content_items (
  id, kind, slug, parent_slug, path, title, summary, body, blocks, sources, metadata,
  cover_image_url, cover_image_alt, status, published_at, sort_order, updated_at
)
SELECT
  'article:are-encryption-standards-obsolete-now',
  'article',
  'are-encryption-standards-obsolete-now',
  '',
  'articles/are-encryption-standards-obsolete-now',
  'Are Encryption Standards Obsolete now?',
  'NIST has set retirement dates for RSA and elliptic-curve cryptography. A new quantum attack falls far short of breaking their post-quantum replacements.',
  article_body.body,
  jsonb_build_array(jsonb_build_object('id', 'markdown-1', 'type', 'markdown', 'content', article_body.body)),
  jsonb_build_array(
    jsonb_build_object('title', 'NIST IR 8547: Transition to Post-Quantum Cryptography Standards - NIST', 'url', 'https://csrc.nist.gov/pubs/ir/8547/final'),
    jsonb_build_object('title', 'Initial Assessment of Anthropic''s Findings on Lattice Cryptography - Cryptography Incident Review Group', 'url', 'https://cirg.org/statements/1/'),
    jsonb_build_object('title', 'After Musk''s RSA rumor, Anthropic says unreleased Claude found a theoretical post-quantum attack - Fortune', 'url', 'https://fortune.com/2026/12/01/elon-musk-rsa-encryption-rumor-anthropic-claude-post-quantum-lattice-cryptography/'),
    jsonb_build_object('title', 'Safeguarding cryptocurrency by disclosing quantum vulnerabilities responsibly - Google Research', 'url', 'https://research.google/blog/safeguarding-cryptocurrency-by-disclosing-quantum-vulnerabilities-responsibly/'),
    jsonb_build_object('title', 'New findings shorten the road to cryptographically relevant quantum computers - Physics World', 'url', 'https://physicsworld.com/a/new-findings-shorten-the-road-to-cryptographically-relevant-quantum-computers/'),
    jsonb_build_object('title', 'Cloudflare targets 2029 for full post-quantum security - Cloudflare Blog', 'url', 'https://blog.cloudflare.com/post-quantum-roadmap/')
  ),
  '{}'::jsonb,
  NULL,
  NULL,
  'published',
  article_body.publication_date,
  0,
  GREATEST(NOW(), article_body.publication_date::timestamp AT TIME ZONE 'UTC')
FROM article_body
WHERE true
ON CONFLICT (kind, slug, parent_slug) DO UPDATE SET
  path = EXCLUDED.path,
  title = EXCLUDED.title,
  summary = EXCLUDED.summary,
  body = EXCLUDED.body,
  blocks = EXCLUDED.blocks,
  sources = EXCLUDED.sources,
  metadata = EXCLUDED.metadata,
  cover_image_url = EXCLUDED.cover_image_url,
  cover_image_alt = EXCLUDED.cover_image_alt,
  status = EXCLUDED.status,
  published_at = EXCLUDED.published_at,
  sort_order = EXCLUDED.sort_order,
  updated_at = EXCLUDED.updated_at;

"""
Script: scripts/build_demo_assets.py
Generates:
1. data/demo_questions.json: 20 curated multi-hop benchmark questions (8 HotpotQA, 6 MuSiQue, 6 2Wiki).
2. data/demo_corpus.json: Pooled corpus of ~55 passages covering gold entities and realistic distractors.
100% deterministic, offline, and self-contained.
"""

import json
from pathlib import Path


def main():
    questions = [
        # --- HotpotQA (8 questions: 4 bridge, 4 comparison) ---
        {
            "id": "hp_demo_01",
            "dataset": "HotpotQA (Distractor)",
            "question_type": "bridge",
            "question": "Were Scott Derrickson and Ed Wood of the same nationality?",
            "gold_titles": ["Scott Derrickson", "Ed Wood"],
            "gold_doc_ids": ["hp_derrickson", "hp_edwood"],
            "short_answer": "yes (both American)"
        },
        {
            "id": "hp_demo_02",
            "dataset": "HotpotQA (Distractor)",
            "question_type": "bridge",
            "question": "What government position was held by the woman who portrayed Corliss Archer in the film Kiss and Tell?",
            "gold_titles": ["Kiss and Tell (1945 film)", "Shirley Temple"],
            "gold_doc_ids": ["hp_kissandtell", "hp_shirleytemple"],
            "short_answer": "Chief of Protocol of the United States"
        },
        {
            "id": "hp_demo_03",
            "dataset": "HotpotQA (Distractor)",
            "question_type": "bridge",
            "question": "Which magazine was founded first, Arthur's Magazine or First for Women?",
            "gold_titles": ["Arthur's Magazine", "First for Women"],
            "gold_doc_ids": ["hp_arthursmag", "hp_firstforwomen"],
            "short_answer": "Arthur's Magazine (1844 vs 1989)"
        },
        {
            "id": "hp_demo_04",
            "dataset": "HotpotQA (Distractor)",
            "question_type": "bridge",
            "question": "The director of the romantic comedy 'Big Stone Gap' is also known for writing which television series?",
            "gold_titles": ["Big Stone Gap (film)", "Adriana Trigiani"],
            "gold_doc_ids": ["hp_bigstonegap", "hp_trigiani"],
            "short_answer": "The Cosby Show"
        },
        {
            "id": "hp_demo_05",
            "dataset": "HotpotQA (Distractor)",
            "question_type": "comparison",
            "question": "Which film came out first, Ed Wood or Doctor Strange?",
            "gold_titles": ["Ed Wood (film)", "Doctor Strange (2016 film)"],
            "gold_doc_ids": ["hp_edwoodfilm", "hp_doctorstrange"],
            "short_answer": "Ed Wood (1994 vs 2016)"
        },
        {
            "id": "hp_demo_06",
            "dataset": "HotpotQA (Distractor)",
            "question_type": "comparison",
            "question": "Are both 'The Voice' and 'American Idol' reality television singing competitions?",
            "gold_titles": ["The Voice (American TV series)", "American Idol"],
            "gold_doc_ids": ["hp_thevoice", "hp_americanidol"],
            "short_answer": "yes"
        },
        {
            "id": "hp_demo_07",
            "dataset": "HotpotQA (Distractor)",
            "question_type": "comparison",
            "question": "Between George Washington and Thomas Jefferson, who served as President of the United States earlier?",
            "gold_titles": ["George Washington", "Thomas Jefferson"],
            "gold_doc_ids": ["hp_washington", "hp_jefferson"],
            "short_answer": "George Washington (1st vs 3rd)"
        },
        {
            "id": "hp_demo_08",
            "dataset": "HotpotQA (Distractor)",
            "question_type": "comparison",
            "question": "Did both Arthur Conan Doyle and Robert Louis Stevenson author 19th-century detective or adventure fiction?",
            "gold_titles": ["Arthur Conan Doyle", "Robert Louis Stevenson"],
            "gold_doc_ids": ["hp_doyle", "hp_stevenson"],
            "short_answer": "yes"
        },

        # --- MuSiQue (6 questions: 4 bridge, 2 comparison) ---
        {
            "id": "mq_demo_01",
            "dataset": "MuSiQue",
            "question_type": "bridge",
            "question": "Who was the spouse of the director of The Dark Knight?",
            "gold_titles": ["The Dark Knight (film)", "Christopher Nolan", "Emma Thomas"],
            "gold_doc_ids": ["mq_darkknight", "mq_nolan"],
            "short_answer": "Emma Thomas"
        },
        {
            "id": "mq_demo_02",
            "dataset": "MuSiQue",
            "question_type": "bridge",
            "question": "What is the capital of the country where the head of government who signed the Camp David Accords was born?",
            "gold_titles": ["Camp David Accords", "Menachem Begin"],
            "gold_doc_ids": ["mq_campdavid", "mq_begin"],
            "short_answer": "Minsk (born in Brest, Belarus)"
        },
        {
            "id": "mq_demo_03",
            "dataset": "MuSiQue",
            "question_type": "bridge",
            "question": "What record label released the album featuring the single recorded by the lead vocalist of Queen?",
            "gold_titles": ["Freddie Mercury", "Mr. Bad Guy"],
            "gold_doc_ids": ["mq_mercury", "mq_badguy"],
            "short_answer": "Columbia Records"
        },
        {
            "id": "mq_demo_04",
            "dataset": "MuSiQue",
            "question_type": "bridge",
            "question": "In what city was the corporate headquarters of the company that acquired the publisher of Woman's World established?",
            "gold_titles": ["Woman's World", "Bauer Media Group"],
            "gold_doc_ids": ["mq_womansworld", "mq_bauermedia"],
            "short_answer": "Hamburg"
        },
        {
            "id": "mq_demo_05",
            "dataset": "MuSiQue",
            "question_type": "comparison",
            "question": "Did the director of Inception and the director of Titanic both win the Academy Award for Best Director?",
            "gold_titles": ["Christopher Nolan", "James Cameron"],
            "gold_doc_ids": ["mq_nolan", "mq_cameron"],
            "short_answer": "no (Nolan had not won at that time; Cameron won for Titanic)"
        },
        {
            "id": "mq_demo_06",
            "dataset": "MuSiQue",
            "question_type": "comparison",
            "question": "Are both Columbia University and Princeton University located in the state of New York?",
            "gold_titles": ["Columbia University", "Princeton University"],
            "gold_doc_ids": ["mq_columbia", "mq_princeton"],
            "short_answer": "no (Princeton is located in New Jersey)"
        },

        # --- 2WikiMultiHopQA (6 questions: 3 bridge, 3 comparison) ---
        {
            "id": "2w_demo_01",
            "dataset": "2WikiMultiHopQA",
            "question_type": "bridge",
            "question": "Who was the maternal grandfather of Prince George of Cambridge?",
            "gold_titles": ["Prince George of Cambridge", "Catherine, Duchess of Cambridge", "Michael Middleton"],
            "gold_doc_ids": ["2w_george", "2w_catherine"],
            "short_answer": "Michael Middleton"
        },
        {
            "id": "2w_demo_02",
            "dataset": "2WikiMultiHopQA",
            "question_type": "bridge",
            "question": "What is the capital of the country where the university attended by Arthur Conan Doyle is located?",
            "gold_titles": ["Arthur Conan Doyle", "University of Edinburgh"],
            "gold_doc_ids": ["2w_doyle", "2w_edinburgh_uni"],
            "short_answer": "Edinburgh (Scotland)"
        },
        {
            "id": "2w_demo_03",
            "dataset": "2WikiMultiHopQA",
            "question_type": "bridge",
            "question": "Which film has the director who died earlier, The Man Who Knew Too Much or Shadow of a Doubt?",
            "gold_titles": ["The Man Who Knew Too Much (1956 film)", "Shadow of a Doubt", "Alfred Hitchcock"],
            "gold_doc_ids": ["2w_tmwktm", "2w_shadowdoubt"],
            "short_answer": "Same director (Alfred Hitchcock, died April 29, 1980)"
        },
        {
            "id": "2w_demo_04",
            "dataset": "2WikiMultiHopQA",
            "question_type": "comparison",
            "question": "Were both Arthur Conan Doyle and Robert Louis Stevenson born in Scotland?",
            "gold_titles": ["Arthur Conan Doyle", "Robert Louis Stevenson"],
            "gold_doc_ids": ["2w_doyle", "2w_stevenson"],
            "short_answer": "yes (both born in Edinburgh, Scotland)"
        },
        {
            "id": "2w_demo_05",
            "dataset": "2WikiMultiHopQA",
            "question_type": "comparison",
            "question": "Which film was released first, Vertigo or Psycho?",
            "gold_titles": ["Vertigo (film)", "Psycho (1960 film)"],
            "gold_doc_ids": ["2w_vertigo", "2w_psycho"],
            "short_answer": "Vertigo (1958 vs 1960)"
        },
        {
            "id": "2w_demo_06",
            "dataset": "2WikiMultiHopQA",
            "question_type": "comparison",
            "question": "Do Harvard University and Princeton University belong to the same athletic conference?",
            "gold_titles": ["Harvard University", "Princeton University", "Ivy League"],
            "gold_doc_ids": ["2w_harvard", "2w_princeton"],
            "short_answer": "yes (Ivy League)"
        }
    ]

    # Build the pooled corpus
    corpus = [
        # Gold entities for HotpotQA
        {"id": "hp_derrickson", "title": "Scott Derrickson", "text": "Scott Derrickson is an American film director, producer, and screenwriter. He directed the 2016 Marvel Studios superhero film Doctor Strange, Sinister, and The Black Phone."},
        {"id": "hp_edwood", "title": "Ed Wood", "text": "Edward Davis Wood Jr. was an American filmmaker, actor, and writer. Born in Poughkeepsie, New York, he is remembered for camp science-fiction films including Plan 9 from Outer Space."},
        {"id": "hp_kissandtell", "title": "Kiss and Tell (1945 film)", "text": "Kiss and Tell is a 1945 American comedy film starring Shirley Temple as Corliss Archer. It tells the story of two adolescent girls causing turmoil in their suburban neighborhood."},
        {"id": "hp_shirleytemple", "title": "Shirley Temple", "text": "Shirley Temple Black was an American actress, singer, and diplomat who began her career as a child star. Later in life, she was named United States Ambassador to Ghana and served as Chief of Protocol of the United States from 1976 to 1977."},
        {"id": "hp_arthursmag", "title": "Arthur's Magazine", "text": "Arthur's Magazine was an American literary periodical published in Philadelphia, founded in 1844 by author T.S. Arthur. It merged with Godey's Lady's Book in May 1846."},
        {"id": "hp_firstforwomen", "title": "First for Women", "text": "First for Women is an American lifestyle magazine for adult women published by Bauer Media Group in Englewood Cliffs, New Jersey, launched in 1989."},
        {"id": "hp_bigstonegap", "title": "Big Stone Gap (film)", "text": "Big Stone Gap is a 2014 American romantic drama comedy film written and directed by Adriana Trigiani, starring Ashley Judd and Patrick Wilson."},
        {"id": "hp_trigiani", "title": "Adriana Trigiani", "text": "Adriana Trigiani is an American novelist, television writer, and film director. She began her television career writing for The Cosby Show and its spin-off A Different World."},
        {"id": "hp_doctorstrange", "title": "Doctor Strange (2016 film)", "text": "Doctor Strange is a 2016 American superhero film directed by Scott Derrickson and produced by Kevin Feige, starring Benedict Cumberbatch as Stephen Strange."},
        {"id": "hp_edwoodfilm", "title": "Ed Wood (film)", "text": "Ed Wood is a 1994 American biographical comedy-drama film directed by Tim Burton and starring Johnny Depp as cult filmmaker Ed Wood."},
        {"id": "hp_thevoice", "title": "The Voice (American TV series)", "text": "The Voice is an American singing competition television series broadcast on NBC, created by John de Mol and based on The Voice of Holland."},
        {"id": "hp_americanidol", "title": "American Idol", "text": "American Idol is an American singing competition television series created by Simon Fuller, premiering in June 2002 on Fox."},
        {"id": "hp_washington", "title": "George Washington", "text": "George Washington was an American military officer and founding father who served as the first President of the United States from 1789 to 1797."},
        {"id": "hp_jefferson", "title": "Thomas Jefferson", "text": "Thomas Jefferson was an American statesman and philosopher who served as the third President of the United States from 1801 to 1809."},
        {"id": "hp_doyle", "title": "Arthur Conan Doyle", "text": "Sir Arthur Conan Doyle was a Scottish writer and physician born in Edinburgh, Scotland. He created the legendary fictional detective Sherlock Holmes."},
        {"id": "hp_stevenson", "title": "Robert Louis Stevenson", "text": "Robert Louis Stevenson was a Scottish novelist and travel writer born in Edinburgh, Scotland, best known for Treasure Island and Strange Case of Dr Jekyll and Mr Hyde."},

        # Gold entities for MuSiQue
        {"id": "mq_darkknight", "title": "The Dark Knight (film)", "text": "The Dark Knight is a 2008 superhero film directed, co-written, and co-produced by Christopher Nolan, starring Christian Bale as Bruce Wayne."},
        {"id": "mq_nolan", "title": "Christopher Nolan", "text": "Christopher Nolan is a British-American filmmaker known for Hollywood blockbusters. He is married to British film producer Emma Thomas, with whom he co-founded Syncopy Inc."},
        {"id": "mq_thomas", "title": "Emma Thomas", "text": "Emma Thomas is a British film producer married to director Christopher Nolan. She has produced all of his feature films since Following in 1998."},
        {"id": "mq_campdavid", "title": "Camp David Accords", "text": "The Camp David Accords were a pair of political agreements signed by Egyptian President Anwar Sadat and Israeli Prime Minister Menachem Begin in September 1978."},
        {"id": "mq_begin", "title": "Menachem Begin", "text": "Menachem Begin was an Israeli politician and founder of Likud who served as Prime Minister. He was born in Brest, Belarus (then Brest-Litovsk in the Russian Empire)."},
        {"id": "mq_minsk", "title": "Minsk", "text": "Minsk is the capital and largest city of Belarus, located on the Svislach and Nyamiha rivers."},
        {"id": "mq_mercury", "title": "Freddie Mercury", "text": "Freddie Mercury was a British singer, songwriter, and record producer, known as the lead vocalist of the rock band Queen. In 1985 he released the solo album Mr. Bad Guy."},
        {"id": "mq_badguy", "title": "Mr. Bad Guy", "text": "Mr. Bad Guy is the debut solo studio album by Queen lead singer Freddie Mercury, released on April 29, 1985 by Columbia Records."},
        {"id": "mq_columbia_rec", "title": "Columbia Records", "text": "Columbia Records is an American record label owned by Sony Music Entertainment, founded in 1887 in Washington, D.C."},
        {"id": "mq_womansworld", "title": "Woman's World", "text": "Woman's World is an American weekly magazine published by Bauer Media Group in Englewood Cliffs, New Jersey, featuring food, fashion, and health advice."},
        {"id": "mq_bauermedia", "title": "Bauer Media Group", "text": "Bauer Media Group is a German multimedia conglomerate founded in 1875 by Ludolph Bauer in Hamburg, Germany."},
        {"id": "mq_cameron", "title": "James Cameron", "text": "James Cameron is a Canadian filmmaker who directed Titanic (1997), winning the Academy Award for Best Director and Best Picture."},
        {"id": "mq_columbia", "title": "Columbia University", "text": "Columbia University is a private Ivy League research university established in 1754 as King's College in New York City, New York."},
        {"id": "mq_princeton", "title": "Princeton University", "text": "Princeton University is a private Ivy League research university in Princeton, New Jersey, founded in 1746."},

        # Gold entities for 2Wiki
        {"id": "2w_george", "title": "Prince George of Cambridge", "text": "Prince George of Wales is a member of the British royal family, the eldest child of William, Prince of Wales, and Catherine, Princess of Wales."},
        {"id": "2w_catherine", "title": "Catherine, Duchess of Cambridge", "text": "Catherine, Princess of Wales is married to William, Prince of Wales. She is the eldest child of Michael Middleton and Carole Middleton."},
        {"id": "2w_middleton", "title": "Michael Middleton", "text": "Michael Francis Middleton is a British former flight dispatcher and businessman, the father of Catherine, Princess of Wales, and grandfather to Prince George."},
        {"id": "2w_edinburgh_uni", "title": "University of Edinburgh", "text": "The University of Edinburgh is a public research university based in Edinburgh, Scotland. Alumni include Sir Arthur Conan Doyle, who studied medicine there."},
        {"id": "2w_tmwktm", "title": "The Man Who Knew Too Much (1956 film)", "text": "The Man Who Knew Too Much is a 1956 American suspense thriller film directed by Alfred Hitchcock, starring James Stewart and Doris Day."},
        {"id": "2w_shadowdoubt", "title": "Shadow of a Doubt", "text": "Shadow of a Doubt is a 1943 American psychological thriller film directed by Alfred Hitchcock, starring Teresa Wright and Joseph Cotten."},
        {"id": "2w_hitchcock", "title": "Alfred Hitchcock", "text": "Sir Alfred Hitchcock was an English film director and producer widely regarded as the 'Master of Suspense'. He died on April 29, 1980 in Bel Air, Los Angeles."},
        {"id": "2w_vertigo", "title": "Vertigo (film)", "text": "Vertigo is a 1958 American psychological thriller film directed and produced by Alfred Hitchcock, starring James Stewart and Kim Novak."},
        {"id": "2w_psycho", "title": "Psycho (1960 film)", "text": "Psycho is a 1960 American psychological horror thriller film directed and produced by Alfred Hitchcock, released on September 8, 1960."},
        {"id": "2w_harvard", "title": "Harvard University", "text": "Harvard University is a private Ivy League research university in Cambridge, Massachusetts, established in 1636."},
        {"id": "2w_ivy", "title": "Ivy League", "text": "The Ivy League is an American collegiate athletic conference comprising eight private research universities in the Northeastern United States including Harvard and Princeton."},

        # Diverse distractor passages
        {"id": "dist_01", "title": "Rotary Printing Press", "text": "The rotary printing press was invented by Richard March Hoe in 1843, enabling continuous web roll printing at high speeds."},
        {"id": "dist_02", "title": "Palisades Interstate Park", "text": "The Palisades Interstate Park spans cliffs along the Hudson River in New Jersey and New York, preserving geological columnar basalts."},
        {"id": "dist_03", "title": "Steam Locomotive Development", "text": "Early steam railway engines revolutionized transportation across the British Isles and mid-Atlantic North America in the 1830s."},
        {"id": "dist_04", "title": "Bergen County Logistics Hub", "text": "Bergen County New Jersey serves as a major freight, distribution, and corporate publishing corridor across the New York metropolitan region."},
        {"id": "dist_05", "title": "Academy Award for Best Director", "text": "The Academy Award for Best Director honors film directors who have exhibited outstanding directing while working in the film industry."},
        {"id": "dist_06", "title": "Godey's Lady's Book", "text": "Godey's Lady's Book was an American women's magazine published in Philadelphia from 1830 to 1898, edited by Sarah Josepha Hale."},
        {"id": "dist_07", "title": "James Stewart Filmography", "text": "James Stewart was an American actor who collaborated frequently with Alfred Hitchcock on Vertigo, Rear Window, Rope, and The Man Who Knew Too Much."},
        {"id": "dist_08", "title": "Brest Fortress", "text": "The Brest Fortress is a 19th-century Russian fortress in Brest, Belarus, recognized as a Soviet Hero Fortress for its defense in 1941."},
        {"id": "dist_09", "title": "Sherlock Holmes Canon", "text": "The Sherlock Holmes canon consists of 56 short stories and 4 novels written by Sir Arthur Conan Doyle between 1887 and 1927."},
        {"id": "dist_10", "title": "Syncopy Films", "text": "Syncopy Inc. is an Anglo-American film production company based in London, founded by director Christopher Nolan and producer Emma Thomas."}
    ]

    out_dir = Path("data")
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(out_dir / "demo_questions.json", "w", encoding="utf-8") as f:
        json.dump({"questions": questions}, f, indent=2)

    with open(out_dir / "demo_corpus.json", "w", encoding="utf-8") as f:
        json.dump({"corpus": corpus}, f, indent=2)

    print(f"Generated {len(questions)} demo questions and {len(corpus)} pooled corpus passages.")


if __name__ == "__main__":
    main()

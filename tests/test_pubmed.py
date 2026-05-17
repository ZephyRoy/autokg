from autokg.pubmed import article_to_paper


def test_article_to_paper_extracts_metadata():
    article = {
        "MedlineCitation": {
            "PMID": "12345",
            "Article": {
                "ArticleTitle": "Gut microbiome and butyrate",
                "Abstract": {"AbstractText": ["Butyrate is associated with intestinal inflammation."]},
                "Journal": {
                    "Title": "Microbiome Example",
                    "JournalIssue": {"PubDate": {"Year": "2024"}},
                },
                "AuthorList": [
                    {"LastName": "Smith", "ForeName": "Alex"},
                    {"CollectiveName": "Microbiome Consortium"},
                ],
                "ELocationID": ["10.1000/example"],
            },
            "MeshHeadingList": [
                {"DescriptorName": "Gastrointestinal Microbiome"},
            ],
        }
    }

    paper = article_to_paper(article, source_query="gut microbiome")

    assert paper.pmid == "12345"
    assert paper.title == "Gut microbiome and butyrate"
    assert paper.abstract == "Butyrate is associated with intestinal inflammation."
    assert paper.journal == "Microbiome Example"
    assert paper.publication_year == 2024
    assert paper.authors == ["Alex Smith", "Microbiome Consortium"]
    assert paper.doi == "10.1000/example"
    assert paper.mesh_terms == ["Gastrointestinal Microbiome"]


def test_article_to_paper_handles_missing_abstract():
    article = {
        "MedlineCitation": {
            "PMID": "12345",
            "Article": {
                "ArticleTitle": "Title only",
                "Journal": {"Title": "Journal"},
            },
        }
    }

    paper = article_to_paper(article, source_query="query")

    assert paper.abstract == ""

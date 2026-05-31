"""Test FGSITC firing on three paragraphs from artcle24092 (善巧方便的智慧).

Bypasses ingest/Google Docs — feeds paragraph text directly into keyword_enrichment.
"""
import sys
sys.stdout.reconfigure(encoding="utf-8")

from state import ParagraphPair
from nodes.keyword_enrichment import keyword_enrichment

# Three paragraphs selected for FGSITC coverage:
# Para A — 大乘, 觀世音菩薩, 菩薩道, 菩提心
# Para B — 菩薩道, 波羅蜜
# Para C — 觀世音菩薩

PARAS = [
    (
        "「善方便」亦為佛教經典所重視。大乘經典《維摩經》云：「欲度人故，以善方便，居毗耶離。」維摩居士以六度行法與各行各業往來，出入無礙，展現善巧方便的典範。《大般涅槃經》言：「有智之人，以善方便，得脫五陰。」此外，宋代四明知禮大師在《大悲懺》儀軌中提到，行者需效法觀世音菩薩發「十大願」：「南無大悲觀世音，願我速知一切法；南無大悲觀世音，願我早得智慧眼；南無大悲觀世音，願我速度一切眾；南無大悲觀世音，願我早得善方便。」其中之一即為「願我早得善方便」。利他、度眾，都需要內涵般若的善巧方便的能力，才能度一切苦厄。所以，大師認為，「方便」不僅是一種方法，更是究竟的智慧。真正的方便，在於幫助眾生開發佛性，走向生命圓滿。他指出：「我們要能給人善方便、善護念，幫助他向上，幫助他發展，幫助他走向真、善、美的世界；甚至幫助他成就菩薩道，成就菩提心，這才是給他最好、最大的『方便』。」",
        "",
    ),
    (
        "大師認為，「給」是布施，是菩薩度化眾生的方式；「人」是社會大眾，是菩薩度化的對象；而「方便」則是善巧方便的體現。善巧方便與般若智慧相應。因此，「方便」其實就是一種智慧權巧，是菩薩度眾、成佛不可缺少的資糧；一個實踐菩薩道的行者，除了必須具備般若智慧，還要有度眾生的方便。「給」人方便，「方便」二字具有波羅蜜的意思。又十波羅蜜之七，即是方便波羅蜜，是菩薩應眾生根機，用種種方法施以教化、接引善巧與勝智。簡單的說，就是能通權達變的意思。此方便與般若相應，知其緣，明其機，能給予得當的接引。",
        "",
    ),
    (
        "讓佛教回到人間，正如佛陀千百億化身，觀世音菩薩三十二應化身一樣，如今人間佛教，以各種方便法門為社會服務、奉獻，和大家結緣，從而將佛法的慈悲與智慧帶到每個地方。在人間佛教的實踐中，大師特別強調服務社會的重要性。無論是「文化出版」、「教育辦學」、「弘法活動」、「慈善事業」，還是「國際弘法」，都是善巧方便智慧的體現。「給人方便」不但是慈悲的流露，更是智慧的運用；「給人方便」不但是道德的實踐，更是思想的開拓。",
        "",
    ),
]

pairs = [
    ParagraphPair(index=i, chinese_text=zh, english_draft=en)
    for i, (zh, en) in enumerate(PARAS)
]

state = {
    "paragraph_pairs": pairs,
    "quotation_matches": [],
    "source_urls": [],
    "footnotes": [],
}

result = keyword_enrichment(state)

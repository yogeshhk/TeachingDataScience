"""
Author: Rajib Deb
Date: 02/10/2024
Description: This is the driver program that starts the MasterChef crew.

Status: reference only. The `crew_ai_crews.master_chef` package it drives is not in this repo (it lived
in the author's original project), and it needs a current crewai release. The import is inside main()
so the file can be imported safely.
"""


def main(url="https://m.media-amazon.com/images/I/51dFvTRE3iL.__AC_SX300_SY300_QL70_FMwebp_.jpg"):
    from crew_ai_crews.master_chef import MasterChefCrew

    # url="https://rumkisgoldenspoon.com/wp-content/uploads/2022/02/Aar-macher-jhol.jpg"
    crew = MasterChefCrew(url=url)
    print(crew.kickoff())


if __name__ == "__main__":
    main()

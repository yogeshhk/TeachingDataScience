#!/bin/bash

sessions=(
"1:AI_Overview"
"2:Python_Overview"
"3:EDA_DataPrep"
"4:Pandas"
"5:ML_Intro"
"6:ML_Concepts"
"7:Sklearn_Workflow"
"8:Feature_Selection"
"9:Linear_Regression"
"10:Logistic_Regression"
"11:Decision_Trees"
"12:Ensemble_RF"
"13:SVM"
"14:Naive_Bayes"
"15:KNN"
"16:KMeans"
"17:PCA"
"18:Titanic_Capstone"
"19:MLOps_Deployment"
"20:ME_Apps"
)

# Convert underscores to spaces for readable titles
format_title() {
    echo "$1" | sed 's/_/ /g'
}

pres_template=$(cat <<'PRES_EOF'
\documentclass[xcolor=dvipsnames,compress,t,pdf,9pt]{beamer}
\input{template_presentation}
\setbeameroption{hide notes}
\graphicspath{{./images/}}
\title[\insertframenumber /\inserttotalframenumber]{ML for Mech Eng (CoEP)}

\begin{document}

	\begin{frame}
	\titlepage
	\end{frame}

	\begin{frame}{Outline}
	    \tableofcontents
	\end{frame}

	\input{about_me}
	\input{seminar_mlcoep_session_SESSION_content}
	\input{thanks}

\end{document}
PRES_EOF
)

cheat_template=$(cat <<'CHEAT_EOF'
\documentclass[8pt,landscape]{article}
\input{template_cheatsheet}
\graphicspath{{images/}}

\begin{document}
\footnotesize

\begin{center}
\Large{\textbf{Machine Learning for Mechanical Engineers at CoEP\ Session SESSION_NUM: SESSION_TITLE}}
\end{center}

\begin{multicols}{2}
\input{seminar_mlcoep_session_SESSION_content}
\end{multicols}

\rule{\linewidth}{0.25pt}
\scriptsize
Copyleft \textcopyleft\  Send suggestions to
\href{http://www.yogeshkulkarni.com}{yogeshkulkarni@yahoo.com}

\end{document}
CHEAT_EOF
)

for session in "${sessions[@]}"; do
    IFS=':' read -r num short <<< "$session"
    title=$(format_title "$short")
    
    # Presentation driver (unchanged)
    pres_content="${pres_template//SESSION/${num}}"
    pres_file="Main_Seminar_MLCoEP_Session_${num}_${short}_Presentation.tex"
    echo "$pres_content" > "$pres_file"
    
    # CheatSheet driver (with formatted title)
    cheat_content="${cheat_template//SESSION_NUM/${num}}"
    cheat_content="${cheat_content//SESSION_TITLE/${title}}"
    cheat_content="${cheat_content//SESSION/${num}}"
    cheat_file="Main_Seminar_MLCoEP_Session_${num}_${short}_CheatSheet.tex"
    echo "$cheat_content" > "$cheat_file"
    
    echo "Fixed $cheat_file"
done

echo "Done: CheatSheet templates fixed"

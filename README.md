# xwOBA model making and leaderboard

## Overview
This repo contains info about an xwOBA model, the process to build it, and application of it to a CSV to make a leaderboard of players.

## Use
1) Make a model. Have a training csv, then follow the instructions in the model_builder script. It will output a .pkl file which can be then used in this leaderboard, or in other parts.
2) Run the leaderboard script to see what players are performing at what levels. You can run it on pitchers, hitters, season long, individual games, etc. There's a setting for pitchers or hitters, and it'll then sort by either highest on top or lowest on top. 
3) On an individual play, you can use the xwoba_play script, by inputting exit velocity and launch angle. Note, that this is mainly for fun. The point of an xwoba model, especially this one that doesn't consider spray angle, won't be all that accurate on any invidual play. The goal is to show a player as a whole. Individual plays won't be that exact, but in terms of predicting future plays and describing a player, that's where this model comes in.

## Validation
You can use the validation scripts to see the correlations between first half of a season xwOBA to second half wOBA with a minimum PA count, or a season correlation between xwOBA and regular wOBA. These results, as indicated with examples, show that with 100 PA in each half, xwOBA out performs wOBA in predicting second half performance. Additionally, it generally is highly correlated with wOBA, as expected, showing its validation. 

## Use Cases
1) Overall performance indicators, both hitters and pitchers (can be converted linearly to the ERA scale to make xERA for pitchers).
2) Luckiness: Can show how players are getting "lucky" or "unlucky" as compared to expectation.
3) Scouting: Can find players that may not have base stats that jump off the page, but had higher qualites of play.
4) Can easily be added to other sheets or reports.
5) Can be used to predict ball in play outcomes, which can be used to build training for other models.

## Credit
-Author: Olav Moeller
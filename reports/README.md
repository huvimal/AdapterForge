`outputs/` holds the answers of seven systems to the same 300 test requests, taken from the CI logs. `python -m adapterforge.score reports/outputs/*.jsonl` repeats the scores in the main README.

The requests and labels come from the Vietnamese test part of [MASSIVE](https://github.com/alexa/massive) by Amazon (FitzGerald et al., 2022), license [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changes: sampled, and converted to JSON.

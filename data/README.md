# Data

**Source:** [Inside Airbnb](https://insideairbnb.com/get-the-data/), Broward County, Florida, December 2024 snapshot. Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

| File | In this repo? | Contents |
|---|---|---|
| `listings.csv` | Yes | Summary file: 17,167 listings, 18 columns (price, room type, location, reviews, availability) |
| `listings_detailed.csv` | No, download it | Detailed file: 75 columns. The notebook takes host response time and rate, Superhost status, guest capacity, bathrooms and bedrooms from it |

To get the detailed file, download `listings.csv.gz` for Broward County from the Inside Airbnb page, unzip it, and save it here as `listings_detailed.csv`. The two files are joined on `id`.

# Iron Ore Prospectivity Mapping from Landsat Imagery
### Barbil–Joda Iron Belt, Keonjhar, Odisha, India

A Python pipeline that uses free Landsat 8/9 surface reflectance data to map iron-oxide and laterite anomalies, using spectral band ratios, Crósta PCA and unsupervised K-Means clustering. Built as a second-year Mine Surveying assignment (Remote Sensing and GIS Applications in Geosciences).

![Summary panel](outputs/output_00_SUMMARY.png)

## Pipeline

1. **Load and scale** Landsat Collection 2 Level-2 bands B2–B7 (`reflectance = DN × 0.0000275 − 0.2`), with fill pixels set to NaN
2. **Mask** vegetation (NDVI ≥ 0.3) and water (NDWI ≥ 0), leaving about 25% of valid pixels for analysis
3. **Compute six spectral indices:** iron oxide ratio, normalised iron index, clay/laterite index, modified iron index (B4/B2 × B6/B5), ferrous iron index and SWIR ratio
4. **Crósta PCA** on the six standardised bands, then interpret PC3 and PC4 from their eigenvector loadings
5. **K-Means clustering** on the standardised indices, with k = 3–8 and the best k chosen by silhouette score

## Results

| Component | Variance | Interpretation |
|---|---|---|
| PC1 | 92.62% | Scene brightness / albedo |
| PC2 | 4.34% | Vegetation vs bare surface |
| PC3 ★ | 1.85% | Iron oxide anomaly |
| PC4 ★ | 0.80% | Clay / laterite anomaly |

- The **Modified Iron Index** showed a clear east–west belt of high values in the northern part of the scene. This is consistent with the trend of the Iron Ore Group ridges.
- **K-Means (k = 3)** separated the scene into vegetation/forest (~68%), iron-rich laterite (~5%) and bare soil/mixed (~27%).
- The index maps, PCA and clustering all point to the same northern zone.

![PCA](outputs/output_09_pca_crosta.png)
![K-Means clusters](outputs/output_10_kmeans_clusters.png)
![Silhouette scores](outputs/output_11_silhouette.png)

## Validation and limitations

- Results were compared **qualitatively** with published GSI geological maps of Keonjhar and with known mine locations. This is a visual comparison, not a statistical accuracy assessment.
- 30 m Landsat pixels cannot resolve individual benches or narrow mineralised zones.
- About 75% of the scene is masked as vegetation or water, so forested ore-bearing ridges are not detected.
- Only a single-date scene was used, and there is no field spectral ground truth.
- Sentinel-2 (10 m) or ASTER (more SWIR bands) would likely improve results.

## Data

Input: Landsat 8/9 Collection 2 Level-2 Surface Reflectance, bands `SR_B2.TIF` to `SR_B7.TIF`, from [USGS EarthExplorer](https://earthexplorer.usgs.gov/) (<10% cloud cover, Keonjhar/Barbil area).
The raw data is **not included** because of its size. To rerun, download a scene covering the area and place the six band files in the project folder.

## How to run

```bash
pip install -r requirements.txt
python mineral_exploration.py
```
The script saves all figures as `output_*.png` and prints an interpretation report to the console.

## Files

- `mineral_exploration.py`: full pipeline
- `outputs/`: result figures
- `report.pdf`: full written report

## Note

The code was developed with AI assistance. Geological interpretation and the written report are my own.
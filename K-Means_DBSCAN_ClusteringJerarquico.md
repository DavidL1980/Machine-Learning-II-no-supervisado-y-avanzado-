### **CLUSTERING**



CLuster es un conjunto de puntos que cumple

1. Máximidad por densidad: si p pertenece a C y q es alcanzable por densidad desde p, entonces e pertenece a C
2. conectividad por densidad: todos los puntos de C están conectados por densidad entre si.





el objetivo es agrupar datos similares en grupos llamados clúster. N ose dispone de etiquetas o clases predefinidas. el algoritmo debe descubrir las estructuras ocultas en los datos.



###### **K-Means**

busca dividir los datos en K grupos (clústeres) donde cada punto pertenece a clúster con el centroide más cercano



***Proceso paso a paso***

1. escoge un número de clúster K
2. Inicializa aleatoriamente K centroides
3. Asigna cada punto al centroide más cercano (usando distancia euclidiana)
4. Recalcula los centroides como la media de los puntos asignados
5. Repite los pasos 3 y 4 hasta que los centroides no cambien significativamente



La formula es la distancia euclidiana.



## **DBSCAN (Density-Based Spatial Clustering of Applications with Noise)**



Agrupa puntos densamente conectados, y marca los puntos en zonas poco densas como ruido (outlier). En lugar de definir cuántos cluster debe haber (como k-means), define que tan densamente poblada debe estar una región. ***Parámetros ppales:***

* e (épsilon): radio de la vecindad
* MinPts: número mínimo de puntos necesarios para formar un clúster  una vecindad



***Tipos de puntos***

* Core point (punto nucleo): tiene al menos MinPts puntos dentro de su radio e
* Border point (punto frontera): está dentro del radio de un core point, pero no tiene suficientes vecinos 
* Nois point (): no pertenece a ningún clúster o vecindario





***Conectividad por densidad***

* Directamente alcanzable por densidad: un punto q es directamente alcanzable desde el punto p que es el punto nucleo
* alcanzable por densidad: q es alcanzable por densidad desde p si existe una cadena de puntos p1, p2, ..., pn
* conectado por densidad: dos puntos p y q son conectados por densidad si existe un punto O tal que, p y q son alcanzables por densidad desde O

&nbsp;



## **CLUSTERING JERARQUICO**



Crea una jerarquía de clusters (como un árbol o dendrograma). No requiere definir K al inicio ( se puede decidir visualmente). hay dos enfoques ppales



1. Aglomeramiento (bottom-up): comienza con cada punto como un cluster individual y fusiona clusters cercanos paso a paso
2. Division (top-down): comienza con todos los puntos en un único cluster y los divide recursivamente





Supongamos un conjutno de datos: X = {x1, x2, x..., xn}. cada punto xi pertence a un vector de dimension d. inicialmente cada punto es un cluster.

* se calcula todas las distancias entre clusters (puntos individuales)
* Fusionamos los dos clusters más cercanos
* Actualizamos la matriz de distancias
* repetimos hasta que queden un solo cluster
* la distancia entre los puntos se realiza con la euclidiana



Método de enlace (Linkage methods)

Tipos

* Single linkage: mínima distancia entre puntos
* Complete linkage: máxima distancia
* Average linkaje: distancia promedio
* Ward linkage: mínimiza la varianza total dentro de los clusters



El resultado del clustering jerárquico se representa mediante un dendrograma, un gráfico que uestras las fusiones de clustering y las distancias a las que se producen

* El eje x representa los puntos de datos
* el eje y representa la distancia o disimilitud a la que se fusionan



cortando el dendrograma a una altura determinada h, se obtiene una partición en k clusters.



Evaluación de la calidad de clusters

* Coeficiente de silueta
* distancia cophenética






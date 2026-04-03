from minisom import MiniSom #herramienta para crear y entrenar SOM
import numpy as np #permite realizar funciones mat
import matplotlib.pyplot as plt #permite realizar graficos
from sklearn import datasets #permite importar conjuntos de datos
from sklearn.preprocessing import MinMaxScaler #normaliza el conjunto de datos

dataset_iris = datasets.load_iris() #llamos al conjunto de datos iris
data_iris = dataset_iris.data #obtenermos los datos de las caracteristicas
target_iris = dataset_iris.target #Obtenemos las respuestas correctas o deseadas
data_iris_normalized = MinMaxScaler().fit_transform(data_iris) #normaliza los datos, primero ordenandolos de menor a mayor para 
#despues transformarlos en un nuevo valor que la red no podra ignorar

labels_iris = {1:'1', 2:'2', 3:'3'} #creamos un diccionario para identificar las clases
data = data_iris_normalized #asignamos los datos normalizados a la variable data
target = target_iris #asignamos las respuestas correctas a la variable target


#CREAMOS SOM

#Definimos las dimensiones del SOM
SOM_X_AXIS_NODES  = 8
SOM_Y_AXIS_NODES  = 8
SOM_N_VARIABLES  = data.shape[1]

#Declaramos el som usando la libreria minisom
som = MiniSom(SOM_X_AXIS_NODES, SOM_Y_AXIS_NODES, SOM_N_VARIABLES)

#Parametros del SOM
ALPHA = 0.5 #tasa de aprendizaje
DECAY_FUNC = 'linear_decay_to_zero'
SIGMA0 = 1.5 
SIGMA_DECAY_FUNC = 'linear_decay_to_one'
NEIGHBORHOOD_FUNC = 'triangle'
DISTANCE_FUNC = 'euclidean'
TOPOLOGY = 'rectangular'
RANDOM_SEED = 123


som = MiniSom(
    SOM_X_AXIS_NODES,
    SOM_Y_AXIS_NODES,
    SOM_N_VARIABLES,
    sigma = SIGMA0, #radio del vecindario
    learning_rate = ALPHA, #tasa de aprendizaje
    neighborhood_function = NEIGHBORHOOD_FUNC, #funcion de vecindario
    activation_distance = DISTANCE_FUNC, #funcion de distancia
    topology = TOPOLOGY, #topologia
    sigma_decay_function = SIGMA_DECAY_FUNC, #funcion de decaimiento del radio
    decay_function = DECAY_FUNC, #funcion de decaimiento de la tasa de aprendizaje
    random_seed = RANDOM_SEED #semilla aleatoria
)

#Entrenamos el SOM eligiendo el camino de entrenarla de forma aleatoria

#El primer parametro es el conjunto de datos
#El segundo parametro es el numero de iteraciones
#El tercer parametro es el verbose que permite ver el progreso
N_ITERATIONS = 5000
som.train_random(data, N_ITERATIONS, verbose = True)


#Visualizamos el SOM, usando pyplot en una sola ventana
plt.figure(figsize=(24, 7)) # Aumentamos el tamaño de la figura para que quepan 3 gráficos

# GRAFICO 1: Mapa de distancia básico
plt.subplot(1, 3, 1) # 1 fila, 3 columnas, posición 1
plt.title("Mapa de Distancias")
plt.pcolor(som.distance_map().T, cmap='gist_yarg')
plt.colorbar()

# GRAFICO 2: Mapa de distancia con marcadores
plt.subplot(1, 3, 2) # 1 fila, 3 columnas, posición 2
plt.title("Clasificación por Marcadores")
plt.pcolor(som.distance_map().T, cmap='gist_yarg') 
plt.colorbar()
markers = ['o', 'x', '^']
colors = ['C0', 'C1', 'C2']
for count, datapoint in enumerate(data):
    w = som.winner(datapoint)  
    plt.plot(w[0]+.5, w[1]+.5, markers[target[count]-1], markerfacecolor='None',
             markeredgecolor=colors[target[count]-1], markersize=12, markeredgewidth=2)

# GRAFICO 3: Dispersión agrupada
plt.subplot(1, 3, 3) # 1 fila, 3 columnas, posición 3
plt.title("Densidad por Clase (Scatter)")
w_x, w_y = zip(*[som.winner(d) for d in data]) #obtenemos las coordenadas (x,y) de la neurona ganadora para cada dato
w_x = np.array(w_x)
w_y = np.array(w_y)

plt.pcolor(som.distance_map().T, cmap='gist_yarg', alpha=.2)
plt.colorbar()
for c in np.unique(target):
    idx_target = target==c
    plt.scatter(w_x[idx_target]+.5+(np.random.rand(np.sum(idx_target))-.5)*.8,
                w_y[idx_target]+.5+(np.random.rand(np.sum(idx_target))-.5)*.8,
                s=50, 
                c=colors[c-1], 
                label=labels_iris[c+1]
                )
plt.legend(loc='upper right')
plt.grid()

# Mostrar todos al final en un solo bloque ajustado
plt.tight_layout() # Asegura que los textos no se encimen unos con otros
plt.show()

"""Genera un arbol de busqueda para el problema del mundo de bloques.

Salida:
    - mundo_bloques_tree.dot con la descripcion Graphviz del grafo.

Requisito:
    pip install graphviz
"""

from graphviz import Digraph

# Crear el grafo
dot = Digraph(comment='Arbol de Busqueda Mundo de Bloques')

# Configuración de nodos
dot.node('S0', 'ESTADO INICIAL\n(CBA, Libre)', shape='doublecircle', color='blue')
dot.node('G', 'META\n(ABC, Libre)', shape='doublecircle', color='orange')

# Definir la ruta de la solución (BFS/DFS)
dot.edge('S0', 'S1', label='Desapilar(C,B)')
dot.node('S1', '(BA, Sujeta C)')

dot.edge('S1', 'S2', label='Soltar(C)')
dot.node('S2', '(BA / C, Libre)')

dot.edge('S2', 'S3', label='Desapilar(B,A)')
dot.node('S3', '(A / C, Sujeta B)')

dot.edge('S3', 'S4', label='Apilar(B,C)')
dot.node('S4', '(A / BC, Libre)')

dot.edge('S4', 'S5', label='Recoger(A)')
dot.node('S5', '(BC, Sujeta A)')

dot.edge('S5', 'G', label='Apilar(A,B)')

# Ramas de error (para mostrar la búsqueda)
dot.edge('S2', 'E1', label='Recoger(C)')
dot.node('E1', '(BA, Sujeta C)\n(REPETIDO)', color='red')

# Generar y guardar
# Guardar el código fuente DOT
with open('mundo_bloques_tree.dot', 'w', encoding='utf-8') as f:
    f.write(dot.source)
print("Gráfico generado como 'mundo_bloques_tree.dot'")
print("\nCódigo del gráfico:")
print(dot.source)
